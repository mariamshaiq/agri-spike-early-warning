"""Synthetic raw data for exercising the pipeline without downloads.

The data have a planted structure: shocks are preceded by news and sometimes by
weather anomalies, and false single-source reports add noise. Results on it show
that the code works. They say nothing about real markets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COMMODITIES, NEWS_START, REGIONS
from .data_sources import EVENTS

#            base price, weekly noise, shocks per year, shock size (log)
PARAMS = {"onion": (1800, 0.035, 2.0, 0.35), "potato": (1200, 0.028, 1.5, 0.28),
          "rice": (3000, 0.007, 0.6, 0.09), "wheat": (2200, 0.007, 0.5, 0.08)}
SOURCES = [f"source{i}.example" for i in range(25)]


def generate(start="2012-01-01", end="2026-09-30", seed=42, signal=True):
    """Return (prices, weather, articles) in the standard raw table formats.

    ``signal=False`` removes every link between evidence and shocks, which gives
    a negative control: news and weather should then add nothing.
    """
    rng = np.random.default_rng(seed)
    weeks = pd.date_range(start, end, freq="W-SUN")
    days = pd.date_range(start, end, freq="D")
    n = len(weeks)
    week_pos = np.clip(weeks.searchsorted(days), 0, n - 1)

    prices, weather_factor, articles = [], {}, []
    for commodity in COMMODITIES:
        base, noise, rate, size = PARAMS[commodity]
        impulse = np.zeros(n)
        rain_mult, heat = np.ones(n), np.zeros(n)
        event_weeks: list[tuple[int, str, int]] = []
        shocks = rng.choice(np.arange(8, n - 4), size=rng.poisson(rate * n / 52), replace=False)
        for s in shocks:
            impulse[s:s + 3] += size * rng.uniform(0.7, 1.3) / 3
            if not signal:
                continue
            if rng.random() < 0.75:
                event_weeks.append((int(s - rng.integers(1, 4)), str(rng.choice(EVENTS)),
                                    int(rng.integers(3, 8))))
            if rng.random() < 0.4:
                rain_mult[s - 6:s] *= 0.15
                heat[s - 6:s] += 2.5
        for _ in range(rng.poisson(6 * n / 52)):  # false single-source reports
            event_weeks.append((int(rng.integers(0, n)), str(rng.choice(EVENTS)), 1))

        x = np.zeros(n)
        for t in range(1, n):
            x[t] = 0.96 * x[t - 1] + noise * rng.standard_normal() + impulse[t]
        season = 0.06 * np.sin(2 * np.pi * weeks.day_of_year / 365.25)
        log_price = np.log(base) + 0.05 * np.arange(n) / 52 + season + x

        for m in range(3):
            offset, jitter = rng.normal(0, 0.05), rng.normal(0, 0.02, len(days))
            modal = np.exp(log_price[week_pos] + offset + jitter)
            arrivals = rng.gamma(4.0, 25.0, len(days))
            arrivals[rng.random(len(days)) < 0.03] = np.nan
            keep = rng.random(len(days)) > 0.1
            prices.append(pd.DataFrame({
                "date": days[keep], "commodity": commodity, "market": f"{commodity}_mandi{m}",
                "modal_price": modal[keep], "min_price": modal[keep] * 0.95,
                "max_price": modal[keep] * 1.05, "arrivals": arrivals[keep]}))

        weather_factor[commodity] = (rain_mult, heat)

        events_by_week: dict[int, list[tuple[str, int]]] = {}
        for w, event, count in event_weeks:
            events_by_week.setdefault(w, []).append((event, count))
        for w, week in enumerate(weeks):
            if week < NEWS_START:
                continue
            count = rng.poisson(6)
            for _ in range(count):
                articles.append(_article(rng, week, commodity, None, rng.normal(-0.5, 2)))
            for event, event_count in events_by_week.get(w, []):
                for source in rng.choice(SOURCES, size=event_count, replace=False):
                    articles.append(_article(rng, week, commodity, event, rng.normal(-3, 1), str(source)))

    weather = _weather(rng, days, weeks, week_pos, weather_factor)
    return pd.concat(prices, ignore_index=True), weather, pd.DataFrame(articles)


def _article(rng, week, commodity, event, tone, source=None):
    row = {"date": week - pd.Timedelta(days=int(rng.integers(0, 7))), "commodity": commodity,
           "source": source or str(rng.choice(SOURCES)), "tone": tone,
           "title": f"{commodity} {event} reported" if event else f"{commodity} market update"}
    row.update({f"event_{e}": int(e == event) for e in EVENTS})
    return row


def _weather(rng, days, weeks, week_pos, factors):
    frames, seen = [], {}
    phase = 2 * np.pi * (days.day_of_year.to_numpy() - 150) / 365.25
    for commodity, regions in REGIONS.items():
        rain_mult, heat = factors[commodity]
        for region in regions:
            monsoon = np.clip(np.sin(phase), 0, None) ** 2 * 12 + 0.3
            precip = rng.gamma(0.6, monsoon / 0.6) * rain_mult[week_pos]
            tmean = 26 + 7 * np.sin(phase + 1) + rng.normal(0, 1.2, len(days)) + heat[week_pos]
            if region.name in seen:  # a region shared by two crops gets one series
                continue
            seen[region.name] = True
            frames.append(pd.DataFrame({
                "date": days, "region": region.name, "lat": region.lat, "lon": region.lon,
                "precip": precip, "tmean": tmean, "tmax": tmean + rng.normal(6, 1, len(days))}))
    return pd.concat(frames, ignore_index=True)
