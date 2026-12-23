"""Specialist agents, the coordinator and the single-agent baseline.

Multi-agent system (the research design):
  1. The price, weather and news specialists each run their own ReAct loop with
     their own tools and file a report: stance, confidence, evidence, claims.
  2. The coordinator reads the classifier's alert and the three reports. It can
     send follow-up questions to any specialist (each answered by a short ReAct
     loop of that specialist) to cross-check claims, then takes an action on the
     classifier's alert: raise, keep or lower it by one grade.

Single-agent baseline: one ReAct agent with every tool and the same total tool
budget, but no division of labour and no cross-checking. Comparing the two is the
research question; comparing both with the classifier alone is the added value.
"""
from __future__ import annotations

import json
import logging

import numpy as np

from .react import ReActAgent, Trajectory
from .store import Context, DataStore
from .tools import NEWS_TOOLS, PRICE_TOOLS, WEATHER_TOOLS, get_classifier_score, grade_shift

log = logging.getLogger(__name__)

REPORT_SCHEMA = {"type": "object", "properties": {
    "stance": {"type": "number", "description": "-1 (spike risk falling) to +1 (spike risk rising)"},
    "confidence": {"type": "number", "description": "0 to 1"},
    "summary": {"type": "string", "description": "Two sentences at most"},
    "evidence": {"type": "array", "items": {"type": "string"}, "description": "Each item names the tool and the number"},
    "claims": {"type": "array", "items": {"type": "string"}, "description": "Supply or policy claims others should cross-check"},
}}

DECISION_SCHEMA = {"type": "object", "properties": {
    "risk_score": {"type": "number", "description": "Probability-like spike risk over the horizon, 0 to 1"},
    "confidence": {"type": "number", "description": "0 to 1"},
    "alert_action": {"type": "string", "enum": ["raise", "keep", "lower"],
                     "description": "Change to the classifier's conformal alert, one grade at most"},
    "rationale": {"type": "string", "description": "Two or three sentences citing the decisive evidence"},
    "corroborated_claims": {"type": "array", "items": {"type": "string"}},
    "discounted_claims": {"type": "array", "items": {"type": "string"}},
}}

_COMMON = ("The task is early warning of sharp rises in Indian wholesale prices of onion, potato, rice and wheat. "
           "A spike means a rise of at least 15%, or one in the crop's top 5% of past rises, over the horizon.")

ROLES = {
    "price": (f"You are the PRICE analyst. {_COMMON} You examine price momentum, volatility, seasonal history, "
              "market arrivals (supply) and district prices, and you can read the statistical classifier's score. "
              "Look for what the classifier may miss: supply shortfalls in arrivals, divergence between districts "
              "and the national average, and seasonal patterns.", PRICE_TOOLS),
    "weather": (f"You are the WEATHER analyst. {_COMMON} You examine rainfall departures and heat in the producing "
                "districts. Judge whether conditions threaten the crop now in the field or arriving at market, "
                "considering the season. Report which districts are affected and how badly.", WEATHER_TOOLS),
    "news": (f"You are the NEWS and POLICY analyst. {_COMMON} You search headlines and official notices for supply "
             "shocks, export measures, stock limits, strikes and crop damage. Count a claim as strong only if "
             "several distinct sources report it. Watch for stories about other countries and for measures that "
             "ease supply (a ban lifted lowers risk). Read the headlines, not only the counts: if any supply "
             "event is tagged or a headline reports one, call search_news on it to see how many distinct "
             "sources report it before you finish.", NEWS_TOOLS),
}

COORDINATOR_ROLE = (f"You are the COORDINATOR of an early-warning team. {_COMMON} The statistical classifier has "
                    "issued a calibrated alert (LOW < WATCH < ELEVATED < HIGH) from price, season and weather data. "
                    "Three specialists have filed reports. Your job: cross-check their claims against each other, "
                    "ask a specialist a follow-up question whenever a claim is uncorroborated or two reports "
                    "conflict, and then decide whether the evidence justifies raising, keeping or lowering the "
                    "classifier's alert by one grade. Keep the alert unless the evidence is specific and "
                    "corroborated: false alarms are costly, and so are missed spikes. Missing evidence is not "
                    "evidence of no risk: if a specialist failed to retrieve its data or reports low confidence, "
                    "ask it a follow-up before you lower the alert, and never cite unchecked data as reassurance.")

SINGLE_ROLE = (f"You are an early-warning ANALYST working alone. {_COMMON} You have every price, weather, news and "
               "policy tool and the classifier's calibrated alert (LOW < WATCH < ELEVATED < HIGH). Investigate, then "
               "decide whether the evidence justifies raising, keeping or lowering the classifier's alert by one "
               "grade. Keep the alert unless the evidence is specific and corroborated.")


def _clip(v, lo, hi, default):
    try:
        return float(np.clip(float(v), lo, hi))
    except (TypeError, ValueError):
        return default


def clean_report(final: dict | None) -> dict:
    final = final or {}
    return {"stance": _clip(final.get("stance"), -1, 1, 0.0), "confidence": _clip(final.get("confidence"), 0, 1, 0.0),
            "summary": str(final.get("summary", ""))[:500],
            "evidence": [str(e)[:300] for e in (final.get("evidence") or [])][:8],
            "claims": [str(c)[:200] for c in (final.get("claims") or [])][:6]}


def clean_decision(final: dict | None) -> dict:
    final = final or {}
    action = final.get("alert_action")
    return {"risk_score": _clip(final.get("risk_score"), 0, 1, np.nan),
            "confidence": _clip(final.get("confidence"), 0, 1, 0.0),
            "alert_action": action if action in ("raise", "keep", "lower") else "keep",
            "rationale": str(final.get("rationale", ""))[:800],
            "corroborated_claims": [str(c)[:200] for c in (final.get("corroborated_claims") or [])][:6],
            "discounted_claims": [str(c)[:200] for c in (final.get("discounted_claims") or [])][:6]}


def _task(store: DataStore, ctx: Context, extra: str = "") -> str:
    return (f"Crop: {ctx.commodity}. Season: {store.season(ctx)}. Horizon: {ctx.horizon} weeks ahead of week t. "
            f"Judge whether the price is likely to spike by week t+{ctx.horizon}.{extra}")


class MultiAgentSystem:
    def __init__(self, backend, specialist_calls: int = 3, followup_calls: int = 2, coordinator_calls: int = 2):
        self.backend = backend
        self.specialists = {name: ReActAgent(name, role, tools, REPORT_SCHEMA, backend, specialist_calls)
                            for name, (role, tools) in ROLES.items()}
        self.followup_calls, self.coordinator_calls = followup_calls, coordinator_calls

    def _followup(self, store, ctx, name, base_report, trajectories) -> callable:
        def ask(args: dict) -> str:
            question = str(args.get("question", "") or json.dumps(args))[:400]
            role, tools = ROLES[name]
            agent = ReActAgent(f"{name}_followup", role, tools, REPORT_SCHEMA, self.backend, self.followup_calls)
            task = _task(store, ctx, f"\n\nYou already reported: {json.dumps(base_report)}\n"
                                     f"The coordinator asks: {question}\nInvestigate and answer in final_answer.")
            traj = agent.run(store, ctx, task)
            trajectories.append(traj)
            report = clean_report(traj.final) if not traj.failed else {"error": "follow-up failed"}
            return json.dumps(report, ensure_ascii=False)
        return ask

    def run(self, store: DataStore, ctx: Context) -> tuple[dict, list[Trajectory]]:
        trajectories, reports = [], {}
        for name, agent in self.specialists.items():
            traj = agent.run(store, ctx, _task(store, ctx))
            trajectories.append(traj)
            reports[name] = {**clean_report(traj.final), "failed": traj.failed}

        classifier = json.loads(json.dumps(get_classifier_score(store, ctx, {}), default=str))
        extra = {f"ask_{n}_agent": (f"send a follow-up question to the {n} analyst, who investigates with its own tools",
                                    self._followup(store, ctx, n, reports[n], trajectories)) for n in ROLES}
        coordinator = ReActAgent("coordinator", COORDINATOR_ROLE, [], DECISION_SCHEMA, self.backend,
                                 self.coordinator_calls, extra_tools=extra)
        task = _task(store, ctx, "\n\nClassifier output: " + json.dumps(classifier) +
                     "\n\nSpecialist reports:\n" + json.dumps(reports, ensure_ascii=False, indent=1))
        traj = coordinator.run(store, ctx, task)
        trajectories.append(traj)
        decision = clean_decision(traj.final if not traj.failed else None)
        decision["failed"] = traj.failed
        decision["followups"] = sum(s.action.startswith("ask_") for s in traj.steps)
        decision["specialist_stances"] = {n: r["stance"] for n, r in reports.items()}
        return decision, trajectories


class SingleAgentSystem:
    def __init__(self, backend, max_tool_calls: int = 9):
        tools = PRICE_TOOLS + WEATHER_TOOLS + NEWS_TOOLS
        self.agent = ReActAgent("single", SINGLE_ROLE, tools, DECISION_SCHEMA, backend, max_tool_calls)

    def run(self, store: DataStore, ctx: Context) -> tuple[dict, list[Trajectory]]:
        traj = self.agent.run(store, ctx, _task(store, ctx))
        decision = clean_decision(traj.final if not traj.failed else None)
        decision["failed"] = traj.failed
        decision["followups"] = 0
        return decision, [traj]


def finalize(decision: dict, classifier_alert: str | None) -> dict:
    """Apply the agent's action to the classifier's alert. A failed run keeps the alert."""
    base = classifier_alert or "WATCH"
    action = "keep" if decision.get("failed") else decision["alert_action"]
    return {**decision, "classifier_alert": base, "applied_action": action, "final_alert": grade_shift(base, action)}
