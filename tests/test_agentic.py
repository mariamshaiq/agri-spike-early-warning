"""Tests for the tool-using multi-agent layer. Offline: synthetic data and a scripted LLM."""
import json

import numpy as np
import pandas as pd
import pytest

from agri_spike import synthetic
from agri_spike.agentic import tools as T
from agri_spike.agentic.agents import MultiAgentSystem, SingleAgentSystem, finalize
from agri_spike.agentic.evaluate import evaluate
from agri_spike.agentic.react import ReActAgent
from agri_spike.agentic.runner import run, select_weeks
from agri_spike.agentic.scripted import ScriptedBackend
from agri_spike.agentic.store import Context, DataStore

WEEK = pd.Timestamp("2024-06-02")  # a Sunday


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    d = tmp_path_factory.mktemp("agentic")
    prices, weather, articles = synthetic.generate(start="2016-01-01", end="2025-06-30", seed=3)
    prices.to_csv(d / "prices.csv", index=False)
    weather.to_csv(d / "weather.csv", index=False)
    articles.to_csv(d / "news.csv", index=False)
    weeks = pd.date_range("2024-01-07", "2025-03-30", freq="W-SUN")
    rng = np.random.default_rng(0)
    rows = [{"week": w, "commodity": c, "horizon": 4, "split": "test", "y": float(rng.random() < 0.15),
             "score": float(rng.random()), "prob": np.nan, "flag": False, "p0": 0.3, "p1": 0.4,
             "alert": rng.choice(["LOW", "WATCH", "ELEVATED", "HIGH"]), "rule": "either", "feature_set": "price_weather"}
            for w in weeks for c in ("onion", "potato")]
    pd.DataFrame(rows).to_csv(d / "pred.csv", index=False)
    pd.DataFrame([{"date": "2024-05-01", "commodity": "onion", "action": "Export duty 2024", "direction": "tightening",
                   "source": "test"},
                  {"date": "2024-07-01", "commodity": "onion", "action": "Future notice", "direction": "easing",
                   "source": "test"}]).to_csv(d / "policy.csv", index=False)
    s = DataStore(str(d / "prices.csv"), str(d / "weather.csv"), str(d / "news.csv"), str(d / "pred.csv"),
                  None, str(d / "policy.csv"))
    s.dir = d
    return s


def _all_tool_outputs(store, ctx):
    out = {}
    for name, tool in T.ALL_TOOLS.items():
        out[name] = json.loads(T.run_tool(tool, store, ctx, "{}"))
    return out


def test_point_in_time_reads(store):
    ctx = Context("onion", WEEK, 4)
    assert store.prices(ctx)["week"].max() <= WEEK
    assert store.articles(ctx, 52)["date"].max() <= WEEK
    assert store.classifier_rows(ctx)["week"].max() == WEEK
    assert "y" not in store.classifier_rows(ctx).columns          # labels are never shown
    assert list(store.notices(ctx, 52)["action"]) == ["Export duty 2024"]  # the July notice is in the future


def test_tools_hide_future_and_years(store):
    ctx = Context("onion", WEEK, 4)
    outputs = _all_tool_outputs(store, ctx)
    text = json.dumps(outputs)
    assert "2024" not in text and "2025" not in text              # blind mode: no calendar years anywhere
    assert "[year]" in text                                       # masked in the policy notice
    for name, result in outputs.items():
        assert "error" not in result or name == "get_district_prices", (name, result)
    assert outputs["get_classifier_score"]["last_4_weeks"][-1]["week"] == "this week (t)"


def test_tool_rejects_bad_arguments(store):
    ctx = Context("onion", WEEK, 4)
    assert "error" in json.loads(T.run_tool(T.ALL_TOOLS["get_price_trend"], store, ctx, "{not json"))
    assert "error" not in json.loads(T.run_tool(T.ALL_TOOLS["get_price_trend"], store, ctx, '{"weeks": "999"}'))


def test_grade_shift_bounds():
    assert T.grade_shift("HIGH", "raise") == "HIGH"
    assert T.grade_shift("LOW", "lower") == "LOW"
    assert T.grade_shift("WATCH", "raise") == "ELEVATED"


def test_react_respects_budget(store):
    agent = ReActAgent("price", "role", T.PRICE_TOOLS, {"type": "object", "properties": {
        "stance": {"type": "number"}}}, ScriptedBackend(), max_tool_calls=2)
    traj = agent.run(store, Context("potato", WEEK, 4), "task")
    assert len(traj.tool_calls()) == 2 and traj.steps[-1].action == "finish" and not traj.failed
    assert all(s.observation for s in traj.steps[:-1])


def test_unusable_reply_keeps_alert(store):
    class Broken:
        def complete_json(self, system, user, schema):
            return None
    decision, trajs = MultiAgentSystem(Broken()).run(store, Context("onion", WEEK, 4))
    final = finalize(decision, "ELEVATED")
    assert decision["failed"] and final["final_alert"] == "ELEVATED" and final["applied_action"] == "keep"


def test_schemas_are_strict():
    from agri_spike.agentic.agents import DECISION_SCHEMA
    from agri_spike.agentic.react import step_schema, _strict
    schema = step_schema(["get_price_trend", "finish"], _strict(DECISION_SCHEMA))

    def check(obj):
        if obj.get("type") == "object":
            assert obj["additionalProperties"] is False and set(obj["required"]) == set(obj["properties"])
            for v in obj["properties"].values():
                check(v)
    check(schema)


def test_multi_and_single_run_and_evaluate(store, tmp_path):
    weeks = select_weeks(store, ["test"], ["onion", "potato"], 4, limit=12)
    budgets = {"specialist": 2, "followup": 1, "coordinator": 1, "single": 6}
    d = run(store, ScriptedBackend(), tmp_path, weeks, 4, ["multi", "single"], budgets)
    assert len(d) == 24 and set(d["system"]) == {"multi", "single"}
    assert (d.loc[d["system"] == "multi", "followups"] == 1).all()
    assert (d.loc[d["system"] == "single", "tool_calls"] <= 6).all()
    again = run(store, ScriptedBackend(), tmp_path, weeks, 4, ["multi", "single"], budgets)  # resumes: no new rows
    assert len(again) == 24
    r = evaluate(str(tmp_path / "decisions.csv"), str(store.dir / "pred.csv"), str(tmp_path), boot=60)
    assert {"classifier", "multi", "single"} <= set(r["skill"]["system"])
    assert (tmp_path / "agent_report.md").exists()
    assert len(r["tool_usage"]) > 0


def test_mask_crops_hides_names():
    from agri_spike.agentic.store import _CROP_RE
    assert _CROP_RE.sub("[crop]", "Onion export ban; प्याज") == "[crop] export ban; [crop]"
