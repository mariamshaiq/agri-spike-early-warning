"""Tests for the properties the methodology depends on, above all no look-ahead."""
import json

import numpy as np
import pandas as pd
import pytest

from agri_spike import agents, conformal, data_sources as ds, evaluation, features as ft, llm, pipeline as pl, synthetic
from agri_spike.config import Config


@pytest.fixture(scope="module")
def raw():
    return synthetic.generate(start="2012-01-01", end="2020-12-31", seed=1)


def build(raw_tables, cfg=None):
    cfg = cfg or Config()
    prices, weather, articles = raw_tables
    weekly = ds.weekly_prices(prices)
    return ft.build_features(weekly, ds.weekly_weather(weather), ds.weekly_news(articles), None, cfg)


# --- aggregation -------------------------------------------------------------

def test_weekly_price_is_arrival_weighted():
    daily = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-01-02"]), "commodity": "onion", "market": ["a", "b"],
        "modal_price": [100.0, 200.0], "min_price": np.nan, "max_price": np.nan, "arrivals": [30.0, 10.0]})
    assert ds.weekly_prices(daily)["price"].iloc[0] == pytest.approx(125.0)


def test_weekly_price_without_arrivals_uses_mean():
    daily = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-01-02"]), "commodity": "onion", "market": ["a", "b"],
        "modal_price": [100.0, 200.0], "min_price": np.nan, "max_price": np.nan, "arrivals": [np.nan, 0.0]})
    assert ds.weekly_prices(daily)["price"].iloc[0] == pytest.approx(150.0)


def test_short_gaps_filled_long_gaps_flagged():
    dates = pd.to_datetime(["2024-01-01", "2024-01-15", "2024-03-04"])
    daily = pd.DataFrame({"date": dates, "commodity": "rice", "market": "a", "modal_price": [10.0, 11.0, 12.0],
                          "min_price": np.nan, "max_price": np.nan, "arrivals": 1.0})
    w = ds.weekly_prices(daily, ffill_limit=2).set_index("week")
    assert w.loc["2024-01-14", "forward_filled"] and w.loc["2024-01-14", "price"] == 10.0
    assert w["long_gap"].sum() == 4  # 6 empty weeks after the second record, 2 filled
    assert w.loc["2024-03-10", "price"] == 12.0


def test_clean_prices_drops_bad_records_and_keeps_only_exact_commodities(tmp_path):
    path = tmp_path / "p.csv"
    pd.DataFrame({
        "Arrival_Date": ["2024-01-01"] * 5, "Commodity": ["Onion", "Onion Green", "Onion", "Onion", "Rice"],
        "Market": list("abcde"), "Modal_Price": [100, 100, -5, 100000, 300],
        "Min_Price": [90, 90, 1, 1, 200], "Max_Price": [110, 110, 2, 200000, 400], "Arrivals_Tonnes": [1, 1, 1, 1, 1],
    }).to_csv(path, index=False)
    out = ds.load_prices_csv(path)
    assert sorted(out["commodity"]) == ["onion", "rice"]


# --- no look-ahead -----------------------------------------------------------

@pytest.mark.parametrize("stream", ["prices", "weather", "articles", "arrivals"])
def test_changing_the_future_never_changes_past_features(raw, stream):
    cutoff = pd.Timestamp("2018-06-03")  # a Sunday: the end of a week
    base = build(raw)
    prices, weather, articles = (t.copy() for t in raw)
    if stream == "prices":
        prices.loc[prices["date"] > cutoff, "modal_price"] *= 3
    elif stream == "arrivals":
        prices.loc[prices["date"] > cutoff, "arrivals"] *= 5
    elif stream == "weather":
        weather.loc[weather["date"] > cutoff, ["precip", "tmean", "tmax"]] += 50
    else:
        articles.loc[articles["date"] > cutoff, ["tone"]] -= 20
        articles.loc[articles["date"] > cutoff, "event_drought"] = 1
    changed = build((prices, weather, articles))

    a = base[base["week"] <= cutoff].reset_index(drop=True)
    b = changed[changed["week"] <= cutoff].reset_index(drop=True)
    assert len(a) == len(b)
    sets = ft.feature_sets(base)
    columns = sorted(set(sets["no_agent"]) | set(sets.get("price_weather_arrivals", [])))
    pd.testing.assert_frame_equal(a[columns], b[columns])


def test_no_feature_set_contains_future_columns(raw):
    frame = agents.build_agent_features(build(raw))
    for name, columns in ft.feature_sets(frame).items():
        leaked = [c for c in columns if c.startswith(("fwd_", "trail_")) or c in ("y", "price", "rationale", "headlines")]
        assert not leaked, (name, leaked)


def test_agent_features_for_a_row_ignore_other_rows(raw):
    frame = build(raw)
    full = agents.build_agent_features(frame)
    alone = agents.build_agent_features(frame.iloc[[100]])
    assert full.loc[100, "agent_risk"] == pytest.approx(alone.loc[0, "agent_risk"])


def test_percentile_uses_only_known_outcomes():
    weeks = pd.date_range("2020-01-05", periods=60, freq="W-SUN")
    df = pd.DataFrame({"week": weeks, "commodity": "onion", "fwd_4": np.r_[np.linspace(0, 0.1, 50), [9.0] * 10]})
    as_of = weeks[50]
    expected = np.quantile(df["fwd_4"][df["week"] + pd.Timedelta(weeks=4) < as_of], 0.95)
    assert ft.percentile_cutoffs(df, 4, as_of, 95)["onion"] == pytest.approx(expected)
    assert expected < 1  # the +900% future returns stayed out


def test_folds_are_purged():
    weeks = pd.date_range("2015-01-04", "2024-12-29", freq="W-SUN")
    df = pd.DataFrame({"week": weeks, "commodity": "onion"})
    as_of = pd.Timestamp("2024-01-01")
    for k in (1, 2, 4):
        fold = pl.split_fold(df, k, as_of, pd.Timestamp("2025-01-01"), 104)
        horizon = pd.Timedelta(weeks=k)
        assert fold.train["week"].max() + horizon < fold.calibration["week"].min()
        assert fold.calibration["week"].max() + horizon < as_of
        assert fold.test["week"].min() >= as_of
        assert fold.calibration["week"].nunique() == 104


# --- labels ------------------------------------------------------------------

def test_labels_threshold_percentile_either():
    cfg = Config()
    weeks = pd.date_range("2020-01-05", periods=200, freq="W-SUN")
    fwd = np.linspace(-0.1, 0.1, 200)
    fwd[-5] = 0.5
    df = pd.DataFrame({"week": weeks, "commodity": "onion", "fwd_4": fwd})
    df.loc[199, "fwd_4"] = np.nan
    as_of = weeks[-1]
    threshold = ft.spike_labels(df, 4, "threshold", as_of, cfg)
    percentile = ft.spike_labels(df, 4, "percentile", as_of, cfg)
    either = ft.spike_labels(df, 4, "either", as_of, cfg)
    assert threshold.sum() == 1
    # 5% of the 195 known outcomes, plus the 4 later rows above the same cutoff.
    assert percentile.sum() == 14
    assert (either.dropna() == ((threshold == 1) | (percentile == 1))[either.notna()].astype(float)).all()
    assert np.isnan(either.iloc[199])


def test_rule_fallback_then_drop():
    cfg = Config(min_train_positives=5, min_train_episodes=2)
    counts = pd.DataFrame([
        {"commodity": "onion", "horizon": 4, "rule": "threshold", "positives": 30, "episodes": 9},
        {"commodity": "onion", "horizon": 4, "rule": "percentile", "positives": 20, "episodes": 8},
        {"commodity": "rice", "horizon": 4, "rule": "threshold", "positives": 1, "episodes": 1},
        {"commodity": "rice", "horizon": 4, "rule": "percentile", "positives": 20, "episodes": 8},
        {"commodity": "wheat", "horizon": 4, "rule": "threshold", "positives": 1, "episodes": 1},
        {"commodity": "wheat", "horizon": 4, "rule": "percentile", "positives": 2, "episodes": 1},
    ])
    rules, notes = ft.resolve_rules(counts, "threshold", 4, cfg)
    assert rules == {"onion": "threshold", "rice": "percentile"}
    assert any("wheat: dropped" in n for n in notes)


def test_episode_count():
    assert ft.count_episodes(pd.Series([0, 1, 1, 0, 1, 0, 0, 1])) == 3


# --- conformal ---------------------------------------------------------------

def _exchangeable(rng, n):
    y = (rng.random(n) < 0.2).astype(int)
    return rng.normal(y * 1.5, 1.0), y


@pytest.mark.parametrize("decay", [1.0, 0.995])
@pytest.mark.parametrize("level", [0.8, 0.9])
def test_class_conditional_coverage_on_exchangeable_data(decay, level):
    rng = np.random.default_rng(0)
    actual = {0: [], 1: []}
    weeks = pd.date_range("2015-01-04", periods=452, freq="W-SUN")  # calibration age as in a real fold
    for _ in range(100):
        s_cal, y_cal = _exchangeable(rng, 400)
        s_test, y_test = _exchangeable(rng, 52)
        model = conformal.WeightedMondrianConformal(decay).fit(s_cal, y_cal, weeks[:400])
        p0, p1 = model.p_values(s_test, weeks[400:])
        hit = conformal.covered(y_test, p0, p1, level)
        for c in (0, 1):
            if (y_test == c).any():
                actual[c].append(hit[y_test == c].mean())
    for c in (0, 1):
        assert np.mean(actual[c]) == pytest.approx(level, abs=0.03)


def test_weighting_adapts_to_drift_better_than_uniform():
    rng = np.random.default_rng(3)
    weeks = pd.date_range("2015-01-04", periods=460, freq="W-SUN")
    gaps = {}
    for decay in (1.0, 0.97):
        hits = []
        for _ in range(40):
            drift = np.linspace(0, 3, 400)  # scores shift upward over calibration
            s_cal = rng.normal(drift, 1.0)
            model = conformal.WeightedMondrianConformal(decay).fit(s_cal, np.zeros(400, int), weeks[:400])
            p0, _ = model.p_values(rng.normal(3, 1.0, 60), weeks[400:])
            hits.append((p0 > 0.1).mean())
        gaps[decay] = abs(np.mean(hits) - 0.9)
    assert gaps[0.97] < gaps[1.0]


def test_p_value_floor_with_few_spikes():
    weeks = pd.date_range("2020-01-05", periods=10, freq="W-SUN")
    labels = np.array([0] * 8 + [1] * 2)
    model = conformal.WeightedMondrianConformal(1.0).fit(np.linspace(0, 1, 10), labels, weeks)
    _, p1 = model.p_values([-100.0], weeks[[-1]])
    assert p1[0] == pytest.approx(1 / 3)


@pytest.mark.parametrize("p0,p1,expected", [
    (0.05, 0.50, "HIGH"), (0.15, 0.50, "ELEVATED"), (0.60, 0.10, "LOW"),
    (0.50, 0.50, "WATCH"), (0.05, 0.05, "WATCH"), (0.15, 0.15, "WATCH"), (0.05, 0.15, "HIGH"),
])
def test_alert_grades(p0, p1, expected):
    assert conformal.grade_alert(p0, p1) == expected


# --- evaluation --------------------------------------------------------------

def test_recall_at_far_respects_limit():
    y = np.array([0] * 90 + [1] * 10)
    score = np.r_[np.linspace(0, 1, 90), np.linspace(0.5, 1.2, 10)]
    fixed = evaluation.recall_at_far(y, score, 0.10)
    assert 0 < fixed <= 1
    assert evaluation.recall_at_far(y, score, 0.0) <= fixed


def test_bootstrap_interval_contains_mean_of_iid():
    rng = np.random.default_rng(0)
    weeks = np.repeat(pd.date_range("2020-01-05", periods=200, freq="W-SUN").to_numpy(), 4)
    values = rng.normal(5, 1, 800)
    lo, hi = evaluation.bootstrap_ci(np.mean, weeks, values, n=200)
    assert lo < 5 < hi and hi - lo < 0.5


# --- agents and LLM ----------------------------------------------------------

def _row(**kw):
    base = {"commodity": "onion", "week": pd.Timestamp("2024-06-02"), "ret_4w": 0.0, "ret_4w_z": 0.0, "vol_4_z": 0.0,
            "rain_anom_4w_z": 0.0, "tmax_anom_z": 0.0, "article_count": 10, "tone_z": 0.0, "article_surge": 1.0,
            "headlines": ""}
    base.update({f"event_{e}_sources": 0 for e in ds.EVENTS})
    base.update(kw)
    return base


def _reports(row):
    return [agents.price_agent(row), agents.weather_agent(row), agents.news_agent(row)]


def test_single_source_claim_is_discounted_and_corroborated_claim_is_not():
    weak = agents.reconcile(_reports(_row(event_export_ban_sources=1)))
    strong = agents.reconcile(_reports(_row(event_export_ban_sources=3)))
    assert weak["agent_uncorroborated"] == 1 and weak["agent_corroborated"] == 0
    assert strong["agent_corroborated"] == 1
    assert strong["agent_risk"] > weak["agent_risk"]
    assert "single-source" in weak["rationale"] and "export_ban" in strong["rationale"]


def test_single_source_claim_confirmed_by_another_agent():
    result = agents.reconcile(_reports(_row(event_drought_sources=1, rain_anom_4w_z=-3.0)))
    assert result["agent_corroborated"] == 1 and "weather data" in result["rationale"]


class FakeLLM:
    def __init__(self, answer):
        self.answer, self.calls, self.prompts = answer, 0, []

    def complete_json(self, system, user, schema):
        self.calls += 1
        self.prompts.append(user)
        return self.answer


def test_llm_cache_replays_and_does_not_store_failures(tmp_path):
    fake = FakeLLM({"risk_score": 0.7})
    cached = llm.CachedBackend(fake, tmp_path)
    assert cached.complete_json("s", "u", {}) == {"risk_score": 0.7}
    assert cached.complete_json("s", "u", {}) == {"risk_score": 0.7}
    assert fake.calls == 1 and cached.hits == 1

    failing = FakeLLM(None)
    cached = llm.CachedBackend(failing, tmp_path)
    cached.complete_json("s", "other", {})
    cached.complete_json("s", "other", {})
    assert failing.calls == 2 and cached.failures == 2


def _frame_of(rows):
    return pd.DataFrame(rows)


def test_llm_respects_budget_and_hides_the_year():
    rows = [_row(event_flood_sources=2, week=pd.Timestamp("2024-06-02") + pd.Timedelta(weeks=i)) for i in range(10)]
    fake = FakeLLM({"risk_score": 0.9, "confidence": 1, "rationale": "because", "discounted_claims": []})
    out = agents.build_agent_features(_frame_of(rows), fake, max_calls=6)
    assert fake.calls == 6 and out["llm_used"].sum() == 3
    assert out.loc[out["llm_used"], "agent_risk"].eq(0.9).all()
    assert not any("2024" in p for p in fake.prompts)
    assert all("week_of_year" in json.loads(p) for p in fake.prompts)


@pytest.mark.parametrize("answer", [None, {"risk_score": "not a number"}, {}])
def test_llm_failure_falls_back_to_rules(answer):
    frame = _frame_of([_row(event_flood_sources=2)])
    rule = agents.build_agent_features(frame)
    out = agents.build_agent_features(frame, FakeLLM(answer), max_calls=2)
    assert not out["llm_used"].iloc[0]
    assert out["agent_risk"].iloc[0] == pytest.approx(rule["agent_risk"].iloc[0])


def test_llm_scores_also_get_their_own_columns_and_feature_sets():
    rows = [_row(event_flood_sources=2, week=pd.Timestamp("2024-06-02") + pd.Timedelta(weeks=i)) for i in range(4)]
    fake = FakeLLM({"risk_score": 0.3, "confidence": 1, "rationale": "r", "discounted_claims": []})
    out = agents.build_agent_features(_frame_of(rows), fake, max_calls=4)  # 2 of 4 weeks judged
    judged = out["llm_used"]
    assert judged.sum() == 2
    assert out.loc[judged, "llm_risk"].eq(0.3).all() and out.loc[~judged, "llm_risk"].isna().all()
    assert out.loc[judged, "llm_flag"].eq(1.0).all() and out.loc[~judged, "llm_flag"].eq(0.0).all()
    rule = agents.build_agent_features(_frame_of(rows))
    assert out.loc[~judged, "agent_risk"].tolist() == pytest.approx(rule.loc[~judged, "agent_risk"].tolist())
    out["article_count"] = 3.0
    sets = ft.feature_sets(out.assign(rain_anom=0.0))
    assert sets["llm_multi"][-2:] == ["llm_risk", "llm_flag"] and sets["llm_single"][-2:] == ["llm_single_risk", "llm_flag"]
    assert "agent_risk" not in sets["llm_multi"] and "llm_risk" not in sets["multi_agent"]
    assert "llm_multi" not in ft.feature_sets(rule.assign(rain_anom=0.0, article_count=3.0))  # no LLM, no LLM sets


def test_offline_backend_replays_saved_answers_only(tmp_path):
    saved = llm.CachedBackend(FakeLLM({"risk_score": 0.6}), tmp_path, "gemini:m")
    saved.complete_json("s", "u", {})
    offline = llm.CachedBackend(llm.OfflineBackend(), tmp_path, "gemini:m")
    assert offline.complete_json("s", "u", {}) == {"risk_score": 0.6}
    assert offline.complete_json("s", "never asked", {}) is None and offline.failures == 1


def test_llm_risk_out_of_range_is_clipped():
    out = agents.build_agent_features(_frame_of([_row(event_flood_sources=2)]),
                                      FakeLLM({"risk_score": 7, "rationale": "x"}), max_calls=2)
    assert out["agent_risk"].iloc[0] == 1.0


def test_anthropic_backend_reads_text_and_rejects_refusal():
    pytest.importorskip("anthropic")
    from types import SimpleNamespace as NS

    backend = llm.AnthropicBackend.__new__(llm.AnthropicBackend)
    import anthropic
    backend._anthropic = anthropic
    backend.model, backend.effort, backend.max_tokens = "m", "low", 100
    reply = NS(stop_reason="end_turn", content=[NS(type="thinking"), NS(type="text", text='{"risk_score": 0.4}')])
    backend.client = NS(beta=NS(messages=NS(create=lambda **kw: reply)))
    assert backend.complete_json("s", "u", {}) == {"risk_score": 0.4}
    reply = NS(stop_reason="refusal", content=[])
    assert backend.complete_json("s", "u", {}) is None


# --- GDELT parsing -----------------------------------------------------------

def _gkg(title, url="https://x.in/a", location="1#India#IN#IN##", themes="", tone="-3.5,1,2"):
    return {"SourceCommonName": "x.in", "DocumentIdentifier": url, "V2Themes": themes, "V2Locations": location,
            "V2Tone": tone, "DATE": "20240102123000", "Extras": f"<PAGE_TITLE>{title}</PAGE_TITLE>"}


def test_gkg_filter_and_event_tags():
    out = ds.articles_from_gkg(pd.DataFrame([
        _gkg("Government imposes onion export ban as prices rise"),
        _gkg("Crispy onion rings recipe"),                          # no supply context
        _gkg("Sweet potato prices rise in market"),                 # a different crop
        _gkg("Buy Normal Wheat from Bhojpur at Wholesale Price of Rs 30/Kg"),  # a listing
        _gkg("Prices of gold rise in market"),                      # no commodity
        _gkg("Enterprise price war"),                               # "price" must not match "rice"
        _gkg("Wheat harvest hit by drought", location="1#USA#US#US##"),  # not India
    ]))
    assert list(out["commodity"]) == ["onion"]
    row = out.iloc[0]
    assert row["event_export_ban"] == 1 and row["event_drought"] == 0 and row["tone"] == -3.5


def test_weekly_news_counts_distinct_sources():
    a = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]), "commodity": "onion",
                      "source": ["a", "a", "b"], "tone": [-1.0, -2.0, -3.0], "title": ["t1", "t2", ""],
                      **{f"event_{e}": [0, 0, 0] for e in ds.EVENTS if e != "flood"}, "event_flood": [1, 1, 0]})
    row = ds.weekly_news(a).iloc[0]
    assert row["article_count"] == 3 and row["event_flood"] == 2 and row["event_flood_sources"] == 1
    assert row["headlines"] == "t1 || t2"


def test_context_only_uses_published_months():
    monthly = pd.DataFrame({"month": pd.date_range("2020-01-01", periods=24, freq="MS"), "commodity": "rice",
                            "global_price": np.arange(100.0, 124.0)})
    weeks = pd.Series(pd.date_range("2021-03-07", "2021-03-21", freq="W-SUN"))
    out = ds.weekly_context(monthly, weeks).set_index("week")
    # Feb 2021 is first available on 10 March. Before that, Jan is the newest.
    assert out.loc["2021-03-07", "global_ret_3m"] == pytest.approx(112 / 109 - 1)
    assert out.loc["2021-03-14", "global_ret_3m"] == pytest.approx(113 / 110 - 1)


def test_stale_context_becomes_missing():
    monthly = pd.DataFrame({"month": pd.date_range("2020-01-01", periods=24, freq="MS"), "commodity": "rice",
                            "global_price": np.arange(100.0, 124.0)})
    out = ds.weekly_context(monthly, pd.Series(pd.to_datetime(["2022-02-06", "2024-06-02"]))).set_index("week")
    assert out["global_ret_3m"].notna().loc["2022-02-06"] and pd.isna(out.loc["2024-06-02", "global_ret_3m"])


def test_export_restriction_wording_is_tagged():
    out = ds.articles_from_gkg(pd.DataFrame([_gkg("First wheat, now onions are on India's restricted export list")]))
    assert out["event_export_ban"].eq(1).all() and set(out["commodity"]) == {"wheat", "onion"}


# --- whole pipeline ----------------------------------------------------------

@pytest.fixture(scope="module")
def full_frame():
    cfg = Config()
    frame = agents.build_agent_features(build(synthetic.generate(seed=2), cfg))
    return frame[(frame["week"] >= cfg.start) & ~frame["long_gap"]].reset_index(drop=True)


def test_random_labels_show_no_skill(full_frame):
    """Leak canary: nothing should predict labels that are pure noise."""
    cfg = Config()
    frame = full_frame.copy()
    rng = np.random.default_rng(0)
    frame["fwd_4"] = rng.permutation(frame["fwd_4"].to_numpy())
    counts = pl.label_counts(frame, cfg)
    rules, _ = ft.resolve_rules(counts, "percentile", 4, cfg)
    features = ft.feature_sets(frame)["multi_agent"]
    preds = pl.run_fold(frame, 4, rules, pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01"), "test", features, "logit_c0.1", cfg)
    known = preds[preds["y"].notna()]
    auc, base = evaluation.pr_auc(known["y"], known["score"]), known["y"].mean()
    assert auc < base + 0.15


def test_full_rule_run_and_alerts(full_frame):
    cfg = Config(horizons=(4,))
    counts = pl.label_counts(full_frame, cfg)
    preds, models, _ = pl.run_rule(full_frame, "either", counts, cfg)
    assert {"persistence", "crop_only", "price_only", "price_weather", "price_weather_arrivals", "no_agent", "single_agent", "multi_agent"} == set(preds["feature_set"])
    assert {"validation", "test", "holdout"} == set(preds["split"])
    multi = preds[(preds["feature_set"] == "multi_agent") & (preds["split"] == "test") & preds["y"].notna()]
    assert evaluation.pr_auc(multi["y"], multi["score"]) > 1.5 * multi["y"].mean()
    table = pl.alert_table(multi).set_index("alert")
    assert table.loc["HIGH", "spike_rate"] > table.loc["LOW", "spike_rate"]
    alerts = pl.latest_alerts(full_frame, "either", counts, models, "multi_agent", cfg)
    assert len(alerts) == 4 and all(a["rationale"] for a in alerts)


def test_arrival_features_measure_supply_against_the_past():
    weeks = pd.date_range("2015-01-04", periods=260, freq="W-SUN")
    days = pd.date_range(weeks[0] - pd.Timedelta(days=6), weeks[-1], freq="D")
    arrivals = np.full(len(days), 100.0)
    arrivals[-28:] = 50.0  # supply halves in the last four weeks
    daily = pd.DataFrame({"date": days, "commodity": "onion", "market": "All India", "modal_price": 1000.0,
                          "min_price": np.nan, "max_price": np.nan, "arrivals": arrivals})
    weekly = ds.weekly_prices(daily)
    assert weekly["arrivals"].iloc[0] == pytest.approx(100.0)  # mean daily arrivals
    frame = ft.build_features(weekly, cfg=Config())
    last = frame.iloc[-1]
    assert last["arr_anom"] == pytest.approx(np.log(0.5))      # vs the same week in earlier years
    assert last["arr_yoy_4w"] == pytest.approx(np.log(0.5))    # vs the same 4 weeks a year earlier
    assert last["arr_chg_4w"] == pytest.approx(np.log(0.5))    # vs the 4 weeks before
    assert frame.iloc[-30]["arr_anom"] == pytest.approx(0.0)


def test_arrivals_are_a_side_branch_of_price_and_weather(raw):
    sets = ft.feature_sets(build(raw))
    assert set(sets["price_weather_arrivals"]) - set(sets["price_weather"]) == set(ft.ARRIVAL_FEATURES)
    assert not set(ft.ARRIVAL_FEATURES) & set(sets["no_agent"])
