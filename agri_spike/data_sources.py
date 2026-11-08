"""Loaders and fetchers for each source in Sec 6 of the methodology.

Everything is reduced to three standard long tables:

prices    date, commodity, market, modal_price, min_price, max_price, arrivals
weather   date, region, lat, lon, precip, tmean, tmax
articles  date, commodity, source, tone, title, event_<name> (0/1)
"""
from __future__ import annotations

import html
import io
import json
import logging
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import COMMODITIES, COMMODITY_LABELS, REGIONS, Region

log = logging.getLogger(__name__)


def week_end(dates) -> pd.Series:
    """Sunday that closes the week containing each date."""
    s = pd.to_datetime(pd.Series(dates)).dt.normalize()
    return s + pd.to_timedelta((6 - s.dt.day_of_week) % 7, unit="D")


# ---------------------------------------------------------------- prices ----

PRICE_ALIASES = {
    "date": ("date", "arrival_date", "price_date", "t", "reported_date"),
    "commodity": ("commodity", "commodity_name", "cmdt_name", "cmdty"),
    "market": ("market", "market_name", "mandi", "mandi_name", "market_id", "district", "district_name"),
    "state": ("state", "state_name"),
    "modal_price": ("modal_price", "p_modal", "modal", "modal_price_rs_quintal", "modal_price_rs_per_quintal"),
    "min_price": ("min_price", "p_min", "min", "min_price_rs_quintal", "min_price_rs_per_quintal"),
    "max_price": ("max_price", "p_max", "max", "max_price_rs_quintal", "max_price_rs_per_quintal"),
    "arrivals": ("arrivals", "qty", "total_qty", "arrival", "arrivals_tonnes", "arrival_tonnes", "arrival_qty", "quantity"),
}


def _standardize_columns(df: pd.DataFrame, column_map: dict | None) -> pd.DataFrame:
    df = df.rename(columns=lambda c: re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_"))
    rename = dict(column_map or {})
    for target, aliases in PRICE_ALIASES.items():
        if target in rename.values():
            continue
        hit = next((a for a in aliases if a in df.columns), None)
        if hit and hit != target:
            rename[hit] = target
    return df.rename(columns=rename)


def load_prices_csv(path, column_map: dict | None = None, chunksize: int = 500_000) -> pd.DataFrame:
    """Read a CEDA/AgMarkNet price CSV, keeping only the four study commodities.

    Column names are matched against common spellings. CEDA's exact schema must
    be confirmed against its README; pass ``column_map`` ({file_col: std_col}) if
    a required column is not recognised.
    """
    allowed = {label: c for c, labels in COMMODITY_LABELS.items() for label in labels}
    parts = []
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        chunk = _standardize_columns(chunk, column_map)
        missing = {"date", "commodity", "modal_price"} - set(chunk.columns)
        if missing:
            raise ValueError(
                f"{path}: missing columns {sorted(missing)}; found {list(chunk.columns)}. "
                "Pass column_map to name them."
            )
        names = chunk["commodity"].astype(str).str.strip().str.lower()
        chunk = chunk[names.isin(allowed)].copy()
        chunk["commodity"] = names[names.isin(allowed)].map(allowed)
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    if df.empty:
        raise ValueError(f"{path}: no rows for commodities {COMMODITIES}")
    return clean_prices(df)


def clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce types and drop impossible records (data-quality risk, Sec 7)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed", dayfirst=False)
    if "market" not in df:
        df["market"] = "unknown"
    if "state" in df:
        df["market"] = df["state"].astype(str) + "/" + df["market"].astype(str)
    for col in ("modal_price", "min_price", "max_price", "arrivals"):
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df else np.nan

    n0 = len(df)
    df = df.dropna(subset=["date", "modal_price"])
    df = df[df["modal_price"] > 0]
    outside = (df["modal_price"] < df["min_price"]) | (df["modal_price"] > df["max_price"])
    df = df[~outside.fillna(False)]
    # Unit/typing errors: more than 5x from that commodity's median in the month.
    # A real spike moves the whole market, so it also moves this median.
    month = df["date"].dt.to_period("M").astype(str)
    median = df.groupby(["commodity", month])["modal_price"].transform("median")
    df = df[df["modal_price"].between(median / 5, median * 5)]
    if n0 - len(df):
        log.info("price cleaning removed %d of %d records", n0 - len(df), n0)
    keep = ["date", "commodity", "market", "modal_price", "min_price", "max_price", "arrivals"]
    return df[keep].sort_values(["commodity", "date"]).reset_index(drop=True)


def weekly_prices(daily: pd.DataFrame, ffill_limit: int = 2) -> pd.DataFrame:
    """Weekly arrival-weighted modal price and coverage log (Sec 5.1, 5.4).

    Weeks with no usable arrivals use the plain mean. Gaps up to ``ffill_limit``
    weeks are forward-filled; longer gaps stay NaN and set ``long_gap``.
    """
    d = daily.copy()
    d["week"] = week_end(d["date"]).values
    d["_has_arr"] = d["arrivals"].fillna(0) > 0
    d["_w"] = d["arrivals"].where(d["_has_arr"], 0.0)
    d["_pw"] = d["modal_price"] * d["_w"]
    grouped = d.groupby(["commodity", "week"], sort=True)
    out = grouped.agg(
        _pw=("_pw", "sum"), _w=("_w", "sum"), mean_price=("modal_price", "mean"),
        n_mandis=("market", "nunique"), n_records=("modal_price", "size"),
        arrival_share=("_has_arr", "mean"),
    ).reset_index()
    out["raw_price"] = np.where(out["_w"] > 0, out["_pw"] / out["_w"].replace(0, np.nan), out["mean_price"])

    frames = []
    for commodity, g in out.groupby("commodity"):
        idx = pd.date_range(g["week"].min(), g["week"].max(), freq="W-SUN", name="week")
        g = g.set_index("week").reindex(idx)
        g["commodity"] = commodity
        g["price"] = g["raw_price"].ffill(limit=ffill_limit)
        g["forward_filled"] = g["raw_price"].isna() & g["price"].notna()
        g["long_gap"] = g["price"].isna()
        g[["n_mandis", "n_records"]] = g[["n_mandis", "n_records"]].fillna(0)
        # Mean daily arrivals over the days reported that week; never forward-filled.
        g["arrivals"] = (g["_w"] / g["n_records"].replace(0, np.nan)).where(g["_w"] > 0)
        frames.append(g.reset_index())
    cols = ["week", "commodity", "price", "n_mandis", "n_records", "arrival_share", "arrivals",
            "forward_filled", "long_gap"]
    return pd.concat(frames, ignore_index=True)[cols]


def crosscheck_prices(weekly: pd.DataFrame, reference: pd.DataFrame, max_lag: int = 4) -> pd.DataFrame:
    """Compare weekly mandi prices with a reference series such as DCA retail (Sec 6).

    ``reference`` has date, commodity, price. Returns 4-week direction agreement
    and the lag of maximum return correlation (positive: reference follows mandi).
    """
    ref = reference.assign(week=week_end(reference["date"]).values)
    ref = ref.groupby(["commodity", "week"], as_index=False)["price"].mean().rename(columns={"price": "ref"})
    rows = []
    for commodity, g in weekly.merge(ref, on=["commodity", "week"]).groupby("commodity"):
        g = g.sort_values("week")
        a, b = g["price"].pct_change(4), g["ref"].pct_change(4)
        valid = a.notna() & b.notna()
        corr = {lag: a.corr(b.shift(-lag)) for lag in range(-max_lag, max_lag + 1)}
        best = max(corr, key=lambda l: -np.inf if pd.isna(corr[l]) else corr[l])
        rows.append({"commodity": commodity, "weeks": int(valid.sum()),
                     "direction_agreement": float((np.sign(a[valid]) == np.sign(b[valid])).mean()),
                     "best_lag_weeks": best, "best_lag_corr": corr[best]})
    return pd.DataFrame(rows)


def fetch_agmarknet_live(api_key: str, commodity: str, limit: int = 1000, timeout: int = 60) -> pd.DataFrame:
    """Current-day snapshot from the data.gov.in OGD API. Live use only (Sec 6)."""
    url = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"
    params = {"api-key": api_key, "format": "json", "limit": limit,
              "filters[commodity]": commodity.capitalize()}
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    records = r.json().get("records", [])
    if not records:
        return pd.DataFrame(columns=["date", "commodity", "market", "modal_price",
                                     "min_price", "max_price", "arrivals"])
    df = _standardize_columns(pd.DataFrame(records), None)
    df["commodity"] = commodity.lower()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    return clean_prices(df)


# --------------------------------------------------------------- weather ----

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_weather(start: str, end: str, cache_dir, pause: float = 1.0, timeout: int = 120) -> pd.DataFrame:
    """Daily ERA5 weather for every producing region, from Open-Meteo (CC BY 4.0).

    Start well before the study window, so anomalies have a climatology to use.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    regions = {r.name: r for rs in REGIONS.values() for r in rs}
    frames = []
    for region in regions.values():
        path = cache_dir / f"weather_{region.name}_{start}_{end}.csv"
        if not path.exists():
            for attempt in range(5):
                r = requests.get(OPEN_METEO_URL, timeout=timeout, params={
                    "latitude": region.lat, "longitude": region.lon,
                    "start_date": start, "end_date": end,
                    "daily": "precipitation_sum,temperature_2m_mean,temperature_2m_max",
                    "timezone": "Asia/Kolkata"})
                if r.status_code != 429:
                    break
                log.info("Open-Meteo rate limit; waiting %d s", 30 * (attempt + 1))
                time.sleep(30 * (attempt + 1))
            r.raise_for_status()
            d = r.json()["daily"]
            pd.DataFrame({
                "date": d["time"], "region": region.name, "lat": region.lat, "lon": region.lon,
                "precip": d["precipitation_sum"], "tmean": d["temperature_2m_mean"],
                "tmax": d["temperature_2m_max"],
            }).to_csv(path, index=False)
            time.sleep(pause)
        frames.append(pd.read_csv(path, parse_dates=["date"]))
    return pd.concat(frames, ignore_index=True)


def weekly_weather(daily: pd.DataFrame) -> pd.DataFrame:
    """Per-commodity weekly weather and anomalies vs. the seasonal norm (Sec 5.2).

    The norm for a week uses earlier years only, so an anomaly never depends on
    the future or on the year it describes.
    """
    d = daily.assign(week=week_end(daily["date"]).values)
    weekly = d.groupby(["region", "week"], as_index=False).agg(
        rain_total=("precip", "sum"), tmean=("tmean", "mean"), tmax=("tmax", "max"))
    frames = []
    for commodity, regions in REGIONS.items():
        names = [r.name for r in regions]
        g = weekly[weekly["region"].isin(names)].groupby("week", as_index=False)[
            ["rain_total", "tmean", "tmax"]].mean()
        g["commodity"] = commodity
        frames.append(g)
    out = pd.concat(frames, ignore_index=True).sort_values(["commodity", "week"])
    woy = out["week"].dt.isocalendar().week.astype(int).clip(upper=52)
    for col, anom in (("rain_total", "rain_anom"), ("tmean", "tmean_anom"), ("tmax", "tmax_anom")):
        norm = out.groupby(["commodity", woy])[col].transform(
            lambda s: s.shift(1).expanding(min_periods=3).mean())
        out[anom] = out[col] - norm
    return out.reset_index(drop=True)


# ------------------------------------------------------------------ news ----

EVENT_PATTERNS = {
    "export_ban": r"export[\s_\-]*(ban(?![a-z])|curb|restrict|duty|prohibit)|"
                  r"(?<![a-z])(ban|bans|banned|banning|prohibit\w*|restrict\w*|curb\w*)[\W_]+(\w+[\W_]+){0,3}?export",
    "drought": r"drought|deficit[\s_\-]+(rain|monsoon)|dry[\s_\-]+spell",
    "flood": r"flood|cyclone|unseasonal[\s_\-]+rain",
    "strike": r"strike|protest|bandh|blockade",
    "conflict": r"conflict|\bwar\b|sanction",
}
EVENTS = tuple(EVENT_PATTERNS)
_EVENT_RE = {k: re.compile(v, re.I) for k, v in EVENT_PATTERNS.items()}
# "India lifts ban on rice export" means supply is easing, the opposite of a ban.
_EASING_RE = re.compile(r"(lift|remov|eas|relax|withdr[ae]w|scrap)\w*[\W_]+(\w+[\W_]+){0,3}?"
                        r"(ban|curb|restrict|duty|prohibit)", re.I)
_COMMODITY_RE = {
    "onion": re.compile(r"(?<![a-z])onions?(?![a-z])", re.I),
    "potato": re.compile(r"(?<![a-z])(?<!sweet )(?<!sweet-)(?<!sweet_)potato(es)?(?![a-z])", re.I),
    "rice": re.compile(r"(?<![a-z])rice(?![a-z])", re.I),
    "wheat": re.compile(r"(?<![a-z])wheat(?![a-z])", re.I),
}
# Without a market or supply word, "onion" mostly finds recipes (Sec 7).
_SUPPLY_RE = re.compile(
    r"price|market|mandi|export|import|crop|farmer|harvest|supply|shortage|production|"
    r"inflation|stock|procure|drought|flood|monsoon|AGRICULTURE", re.I)
# Marketplace listings such as "Buy Normal Wheat from Bhojpur at Wholesale Price of Rs 30/Kg".
_LISTING_RE = re.compile(r"^\s*buy\b.*\bat wholesale price", re.I)
# Paid market-research releases ("Rice Protein Market Size to Reach USD 436 Million").
_PRESS_RELEASE_RE = re.compile(r"market\s+(size|share|report|research|analysis|growth|forecast|trends|outlook)\b|"
                               r"\bCAGR\b|\bUSD\s*[\d.,]+\s*(billion|million|bn|mn)\b", re.I)
_TITLE_RE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.S)
# India as the location's country (third field). A bare "#IN#" also matches the
# US state of Indiana, whose GKG feature id is "IN".
_INDIA_LOCATION_RE = re.compile(r"(^|;)\d#[^#]*#IN#")
# Exports from gkg_bigquery_sql() filter on country in BigQuery and carry this marker.
INDIA_FILTERED = "COUNTRY#IN#"


def _skip_title(title: str) -> bool:
    return bool(_LISTING_RE.search(title) or _PRESS_RELEASE_RE.search(title))

GKG_COLS = {3: "SourceCommonName", 4: "DocumentIdentifier", 8: "V2Themes", 10: "V2Locations",
            15: "V2Tone", 1: "DATE", 26: "Extras"}


def articles_from_gkg(gkg: pd.DataFrame) -> pd.DataFrame:
    """Filter raw GKG rows to India + commodity + supply context, then tag events.

    Text comes from the title and URL, not the article body (Sec 6). Themes only
    help confirm supply context: on real GDELT rows they tagged an export-ban story
    as "flood" and a crop-science story as "conflict", so they never set event flags.
    An article naming two commodities yields one row for each.
    """
    rows = []
    for rec in gkg.itertuples(index=False):
        locations, url = str(rec.V2Locations), str(rec.DocumentIdentifier)
        if locations != INDIA_FILTERED and not _INDIA_LOCATION_RE.search(locations):
            continue
        match = _TITLE_RE.search(str(rec.Extras))
        title = " ".join(html.unescape(match.group(1)).split()) if match else ""
        if _skip_title(title):
            continue
        subject = f"{title} {url}"
        if not _SUPPLY_RE.search(f"{subject} {rec.V2Themes}"):
            continue
        for commodity, pattern in _COMMODITY_RE.items():
            if pattern.search(subject):
                try:
                    tone = float(str(rec.V2Tone).split(",")[0])
                except ValueError:
                    tone = np.nan
                row = {"date": pd.to_datetime(str(rec.DATE)[:8], format="%Y%m%d"),
                       "commodity": commodity, "source": rec.SourceCommonName,
                       "tone": tone, "title": title}
                row.update({f"event_{k}": int(bool(p.search(subject))) for k, p in _EVENT_RE.items()})
                if _EASING_RE.search(subject):
                    row["event_export_ban"] = 0
                rows.append(row)
    cols = ["date", "commodity", "source", "tone", "title"] + [f"event_{k}" for k in EVENTS]
    return pd.DataFrame(rows, columns=cols)


def parse_gkg_zip(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        raw = z.read(z.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw), sep="\t", header=None, encoding="utf-8", encoding_errors="replace",
                     usecols=list(GKG_COLS), quoting=3, dtype=str, on_bad_lines="skip")
    return df.rename(columns=GKG_COLS)


def fetch_gkg_sampled(start: str, end: str, out_csv, every_hours: int = 6, workers: int = 4,
                      timeout: int = 120) -> pd.DataFrame:
    """Download a time sample of raw GKG 2.0 files and keep matching articles.

    Free and needs no account, but a sample understates counts compared with the
    BigQuery route. Resumes from ``out_csv``'s companion list of finished files.
    """
    out_csv = Path(out_csv)
    done_path = out_csv.with_suffix(".done.txt")
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    listing = requests.get("https://data.gdeltproject.org/gdeltv2/masterfilelist.txt", timeout=600).text
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    urls = []
    for line in listing.splitlines():
        url = line.split(" ")[-1]
        if not url.endswith(".gkg.csv.zip"):
            continue
        stamp = url.rsplit("/", 1)[-1][:14]
        if stamp[10:14] != "0000" or int(stamp[8:10]) % every_hours:
            continue
        if lo <= pd.Timestamp(stamp[:8]) <= hi and url not in done:
            urls.append(url)
    log.info("%d GKG files to fetch", len(urls))

    def fetch_one(url: str) -> pd.DataFrame:
        r = requests.get(url.replace("http://", "https://"), timeout=timeout)
        r.raise_for_status()
        return articles_from_gkg(parse_gkg_zip(r.content))

    # Results are written here, in one thread, so the CSV and resume list stay intact.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_one, url): url for url in urls}
        for i, future in enumerate(as_completed(futures)):
            url = futures[future]
            try:
                articles = future.result()
            except (requests.RequestException, zipfile.BadZipFile, ValueError) as exc:
                log.warning("skipped %s: %s", url, exc)
                continue
            if not articles.empty:
                articles.to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            with done_path.open("a") as f:
                f.write(url + "\n")
            if i % 100 == 0:
                log.info("GKG %d/%d", i, len(urls))
    if not out_csv.exists():
        raise ValueError(f"No matching articles between {start} and {end}")
    return load_articles_csv(out_csv)


def gkg_bigquery_sql(start: str = "2015-02-18", end: str = "2026-12-31") -> str:
    """Query for the full GKG. Export the result to CSV, then use load_gkg_export."""
    word = r"(^|[^a-z])(onions?|potato(es)?|rice|wheat)([^a-z]|$)"
    title_word = r"<page_title>([^<]*[^a-z<])?(onions?|potato(es)?|rice|wheat)([^a-z]|$)"
    india = r"(^|;)[0-9]#[^#]*#IN#"
    return f"""-- Check the bytes scanned estimate against the BigQuery free tier before running.
-- About 0.26 TB per year of GKG: the free sandbox allows 1 TB a month, so query up to about 3 years at a time.
SELECT DATE, SourceCommonName, DocumentIdentifier, V2Themes,
  '{INDIA_FILTERED}' AS V2Locations, V2Tone,
  CONCAT('<PAGE_TITLE>', IFNULL(REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>'), ''), '</PAGE_TITLE>') AS Extras
FROM `gdelt-bq.gdeltv2.gkg_partitioned`
WHERE _PARTITIONTIME BETWEEN TIMESTAMP('{start}') AND TIMESTAMP('{end}')
  AND REGEXP_CONTAINS(V2Locations, r'{india}')
  AND (REGEXP_CONTAINS(LOWER(DocumentIdentifier), r'{word}')
       OR REGEXP_CONTAINS(LOWER(Extras), r'{title_word}'))
"""


def load_gkg_export(path) -> pd.DataFrame:
    """Load a BigQuery export of gkg_bigquery_sql() into the articles table."""
    return articles_from_gkg(pd.read_csv(path, dtype=str))


def load_articles_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def add_finbert_sentiment(articles: pd.DataFrame, batch_size: int = 32) -> pd.DataFrame:
    """Add a FinBERT positive-minus-negative score per title (Sec 6). Optional."""
    from transformers import pipeline  # imported here: large optional dependency

    classify = pipeline("text-classification", model="ProsusAI/finbert", top_k=None, truncation=True)
    titles = articles["title"].fillna("").astype(str).tolist()
    scores = []
    for result in classify(titles, batch_size=batch_size):
        by_label = {x["label"].lower(): x["score"] for x in result}
        scores.append(by_label.get("positive", 0.0) - by_label.get("negative", 0.0))
    out = articles.copy()
    out["sentiment"] = scores
    out.loc[out["title"].fillna("") == "", "sentiment"] = np.nan
    return out


def add_topics(articles: pd.DataFrame, fit_before, n_topics: int = 10, seed: int = 42,
               min_titles: int = 200) -> pd.DataFrame:
    """Add a BERTopic topic per title (Sec 6). Optional.

    The model is fit only on titles dated before ``fit_before``, then applied to
    all of them. Fitting on later titles would leak future events into features.
    """
    from bertopic import BERTopic  # imported here: large optional dependency
    from umap import UMAP

    out = articles.copy()
    titles = out["title"].fillna("").astype(str)
    usable = titles != ""
    train = titles[usable & (pd.to_datetime(out["date"]) < pd.Timestamp(fit_before))].drop_duplicates()
    if len(train) < min_titles:
        raise ValueError(f"Only {len(train)} usable titles before {fit_before}; need {min_titles} to fit topics.")
    model = BERTopic(embedding_model="all-MiniLM-L6-v2", nr_topics=n_topics + 1, min_topic_size=10,
                     umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=seed))
    model.fit(train.tolist())
    out["topic"] = np.nan
    assigned, _ = model.transform(titles[usable].tolist())
    out.loc[usable, "topic"] = assigned
    log.info("topics:\n%s", model.get_topic_info()[["Topic", "Count", "Name"]].to_string(index=False))
    return out


def weekly_news(articles: pd.DataFrame) -> pd.DataFrame:
    """Weekly counts, tone and event flags, with distinct sources per event (Sec 5.2)."""
    a = articles.copy()
    a["week"] = week_end(a["date"]).values
    rows = []
    has_sent = "sentiment" in a
    has_topic = "topic" in a
    # Topic -1 is BERTopic's "no topic" group: it carries no theme of its own.
    topic_ids = [int(t) for t in sorted(a["topic"].dropna().unique()) if t >= 0] if has_topic else []
    for (commodity, week), g in a.groupby(["commodity", "week"]):
        row = {"commodity": commodity, "week": week, "article_count": len(g),
               "n_sources": g["source"].nunique(), "avg_tone": g["tone"].mean()}
        if has_sent:
            row["avg_sentiment"] = g["sentiment"].mean()
        for e in EVENTS:
            hits = g[g[f"event_{e}"] == 1]
            row[f"event_{e}"] = len(hits)
            row[f"event_{e}_sources"] = hits["source"].nunique()
        if has_topic:
            shares = g["topic"].value_counts(normalize=True)
            row.update({f"topic_{t}": float(shares.get(t, 0.0)) for t in topic_ids})
        titles = g["title"].dropna().astype(str)
        row["headlines"] = " || ".join(titles[titles != ""].drop_duplicates().head(5))
        rows.append(row)
    return pd.DataFrame(rows)


def fetch_gdelt_headlines(query: str, max_records: int = 25, timeout: int = 60) -> pd.DataFrame:
    """Recent headlines from the GDELT DOC 2.0 API. Live demo only, never training (Sec 6)."""
    r = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", timeout=timeout, params={
        "query": query, "mode": "artlist", "maxrecords": max_records, "format": "json", "sort": "datedesc"})
    r.raise_for_status()
    try:
        items = r.json().get("articles", [])
    except ValueError as exc:  # GDELT answers rate limiting with plain text
        raise RuntimeError(f"GDELT DOC API: {r.text[:120]}") from exc
    return pd.DataFrame(items)


# ------------------------------------------- GDELT DOC 2.0 history (free) ----
# A free alternative to the BigQuery GKG route. The DOC API searches news from
# January 2017, returns at most 250 articles per request and asks for a pause of
# several seconds between requests. Every raw response is saved, so the dataset
# can be rebuilt exactly even though the live index may change later.

DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
DOC_START = "2017-01-01"
DOC_MAX_RECORDS = 250
# One OR group per query: GDELT rejects queries with two. Market and supply
# context is checked afterwards with the same rules as the GKG route.
DOC_QUERIES = {"onion": "(onion OR onions)", "potato": "(potato OR potatoes)", "rice": "rice", "wheat": "wheat"}
DOC_FILTERS = "sourcecountry:india sourcelang:english"
_DOC_HEADERS = {"User-Agent": "agri-spike-research/1.0"}


def _doc_request(params: dict, raw_path: Path, pause: float, timeout: int = 90, tries: int = 24,
                 backoff: float = 300.0) -> dict:
    """One DOC API call, cached on disk. GDELT signals overload with a plain-text reply.

    A refusal is followed by a long wait (5 minutes by default): retrying sooner
    keeps GDELT's throttle engaged. 24 tries cover about two hours of throttling.
    """
    if raw_path.exists():
        return json.loads(raw_path.read_text(encoding="utf-8"))
    for attempt in range(tries):
        time.sleep(pause)
        try:
            r = requests.get(DOC_URL, params=params, headers=_DOC_HEADERS, timeout=timeout)
            text = r.text.strip()
        except requests.RequestException as exc:
            text, r = f"request failed: {exc}", None
        if r is not None and r.ok and (text == "" or text.startswith("{")):
            data = json.loads(text, strict=False) if text else {}
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(json.dumps(data), encoding="utf-8")
            return data
        log.info("GDELT DOC API not ready (%s); waiting %d s", text[:50], backoff)
        time.sleep(backoff)
    raise RuntimeError(f"GDELT DOC API gave no answer after {tries} tries: {params}")


def articles_from_doc(items: list[dict], commodity: str, tone_by_day: dict | None = None) -> pd.DataFrame:
    """DOC API article list for one commodity -> the standard articles table.

    Uses the same title rules as the GKG route: the commodity must be named in the
    title or URL, with a market or supply word, and marketplace listings are
    dropped. Tone is the GDELT daily average for that commodity's coverage, as the
    article list carries no per-article tone.
    """
    tone_by_day = tone_by_day or {}
    rows, seen = [], set()
    for item in items:
        url, title = str(item.get("url", "")), " ".join(str(item.get("title", "")).split())
        if url in seen or _skip_title(title):
            continue
        subject = f"{title} {url}"
        if not (_COMMODITY_RE[commodity].search(subject) and _SUPPLY_RE.search(subject)):
            continue
        seen.add(url)
        date = pd.to_datetime(str(item.get("seendate", ""))[:8], format="%Y%m%d", errors="coerce")
        if pd.isna(date):
            continue
        row = {"date": date, "commodity": commodity, "source": item.get("domain", ""),
               "tone": tone_by_day.get(date.strftime("%Y%m%d"), np.nan), "title": title, "url": url}
        row.update({f"event_{k}": int(bool(p.search(subject))) for k, p in _EVENT_RE.items()})
        if _EASING_RE.search(subject):
            row["event_export_ban"] = 0
        rows.append(row)
    cols = ["date", "commodity", "source", "tone", "title", "url"] + [f"event_{k}" for k in EVENTS]
    return pd.DataFrame(rows, columns=cols)


def fetch_news_doc(start: str, end: str, out_csv, raw_dir, commodities=COMMODITIES, pause: float = 15.0,
                   window_days: int = 7) -> pd.DataFrame:
    """Weekly article lists plus daily tone from the GDELT DOC API, for each commodity.

    About 470 requests per commodity for 2017-2025; at 15 s apart that is about
    2 hours per commodity. Interrupted runs resume from the saved responses.
    """
    lo, hi = max(pd.Timestamp(start), pd.Timestamp(DOC_START)), pd.Timestamp(end)
    raw_dir = Path(raw_dir)
    frames, capped = [], []
    for commodity in commodities:
        query = f"{DOC_QUERIES[commodity]} {DOC_FILTERS}"
        tone_by_day = {}
        for year in range(lo.year, hi.year + 1):
            y0, y1 = max(lo, pd.Timestamp(f"{year}-01-01")), min(hi, pd.Timestamp(f"{year}-12-31 23:59:59"))
            data = _doc_request({"query": query, "mode": "timelinetone", "format": "json",
                                 "startdatetime": y0.strftime("%Y%m%d%H%M%S"),
                                 "enddatetime": y1.strftime("%Y%m%d%H%M%S")},
                                raw_dir / commodity / f"tone_{year}.json", pause)
            for series in data.get("timeline", []):
                tone_by_day.update({p["date"][:8]: p["value"] for p in series.get("data", [])})
        windows = pd.date_range(lo, hi, freq=f"{window_days}D")
        for i, w0 in enumerate(windows):
            w1 = min(w0 + pd.Timedelta(days=window_days) - pd.Timedelta(seconds=1), hi)
            data = _doc_request({"query": query, "mode": "artlist", "maxrecords": DOC_MAX_RECORDS,
                                 "format": "json", "sort": "hybridrel",
                                 "startdatetime": w0.strftime("%Y%m%d%H%M%S"),
                                 "enddatetime": w1.strftime("%Y%m%d%H%M%S")},
                                raw_dir / commodity / f"articles_{w0:%Y%m%d}.json", pause)
            items = data.get("articles", [])
            if len(items) >= DOC_MAX_RECORDS:
                capped.append(f"{commodity} {w0.date()}")
            frames.append(articles_from_doc(items, commodity, tone_by_day))
            if i % 25 == 0:
                log.info("%s: week %d/%d", commodity, i + 1, len(windows))
    if capped:
        log.warning("%d windows hit the %d-article cap (counts there are a floor): %s",
                    len(capped), DOC_MAX_RECORDS, ", ".join(capped[:10]))
    out = pd.concat(frames, ignore_index=True).drop_duplicates(["commodity", "url"])
    out = out.sort_values(["commodity", "date"]).reset_index(drop=True)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


# --------------------------------------------------------- global context ---

# The World Bank changes this link when it publishes, so "latest" looks it up first.
PINK_SHEET_URL = ("https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/"
                  "related/CMO-Historical-Data-Monthly.xlsx")
PINK_SHEET_PAGE = "https://www.worldbank.org/en/research/commodity-markets"
PINK_SERIES = {"rice": "Rice, Thai 5%", "wheat": "Wheat, US HRW"}


def latest_pink_sheet_url(timeout: int = 60) -> str:
    """Find the current file on the World Bank page, or fall back to the known link."""
    try:
        page = requests.get(PINK_SHEET_PAGE, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        page.raise_for_status()
        found = re.search(r"https?://[^\"']*CMO-Historical-Data-Monthly\.xlsx", page.text)
    except requests.RequestException as exc:
        log.warning("could not read the World Bank page: %s", exc)
        return PINK_SHEET_URL
    if not found:
        log.warning("no Pink Sheet link on the World Bank page; using the known link")
        return PINK_SHEET_URL
    return found.group(0)


def load_pink_sheet(path_or_url="latest") -> pd.DataFrame:
    """Monthly global rice and wheat benchmarks: month, commodity, global_price."""
    if str(path_or_url) == "latest":
        path_or_url = latest_pink_sheet_url()
    if str(path_or_url).startswith("http"):
        r = requests.get(path_or_url, timeout=120)
        r.raise_for_status()
        source = io.BytesIO(r.content)
    else:
        source = path_or_url
    raw = pd.read_excel(source, sheet_name="Monthly Prices", header=None)
    header = next(i for i in range(15) if raw.iloc[i].astype(str).str.contains("Rice, Thai 5%").any())
    data = raw.iloc[header + 1:].copy()
    data.columns = raw.iloc[header].astype(str).str.strip()
    data = data.rename(columns={data.columns[0]: "month"})
    data = data[data["month"].astype(str).str.fullmatch(r"\d{4}M\d{2}")]
    month = pd.to_datetime(data["month"].astype(str).str.replace("M", "-"), format="%Y-%m")
    frames = []
    for commodity, column in PINK_SERIES.items():
        frames.append(pd.DataFrame({"month": month.values, "commodity": commodity,
                                    "global_price": pd.to_numeric(data[column], errors="coerce").values}))
    out = pd.concat(frames, ignore_index=True).dropna()
    newest = out["month"].max()
    if newest < pd.Timestamp.today() - pd.Timedelta(days=100):
        log.warning("Pink Sheet ends %s: weeks after that have no global context", newest.date())
    return out


def weekly_context(monthly: pd.DataFrame, weeks: pd.Series, max_age_days: int = 75) -> pd.DataFrame:
    """Align monthly benchmarks to weeks using only months already published.

    A month is assumed available from the 10th of the following month, so each
    weekly value reflects the Pink Sheet as it stood then. Rice and wheat only.
    Values older than ``max_age_days`` become NaN, so a stale file cannot pass
    old prices off as current.
    """
    m = monthly.sort_values(["commodity", "month"]).copy()
    m["global_ret_3m"] = m.groupby("commodity")["global_price"].pct_change(3)
    m["global_ret_12m"] = m.groupby("commodity")["global_price"].pct_change(12)
    m["available"] = m["month"] + pd.offsets.MonthBegin(1) + pd.Timedelta(days=9)
    calendar = pd.DataFrame({"week": pd.Series(weeks).drop_duplicates().sort_values()})
    frames = []
    for commodity, g in m.groupby("commodity"):
        merged = pd.merge_asof(calendar, g[["available", "global_ret_3m", "global_ret_12m"]],
                               left_on="week", right_on="available",
                               tolerance=pd.Timedelta(days=max_age_days))
        frames.append(merged.drop(columns="available").assign(commodity=commodity))
    return pd.concat(frames, ignore_index=True)
