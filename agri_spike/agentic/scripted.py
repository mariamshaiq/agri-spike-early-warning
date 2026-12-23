"""A deterministic stand-in for an LLM, for smoke tests and dry runs without an API key.

It follows a fixed script: call each available tool once (in order, with default
arguments) until the budget runs out, then finish with crude numeric heuristics
read from the observations. It exercises every code path of the ReAct loop,
the tools, the follow-ups and the evaluation. Its numbers are NOT results.
"""
from __future__ import annotations

import json
import re

import numpy as np


def _numbers(text: str, key: str) -> list[float]:
    return [float(v) for v in re.findall(rf'"{key}":\s*(-?\d+(?:\.\d+)?)', text)]


class ScriptedBackend:
    def complete_json(self, system: str, user: str, schema: dict) -> dict | None:
        actions = schema["properties"]["action"]["enum"]
        done = set(re.findall(r"^Action: (\S+)$", user, re.M))
        todo = [a for a in actions if a != "finish" and a not in done]
        # Coordinators ask at most one follow-up; everyone else walks through their tools.
        if any(a.startswith("ask_") for a in done):
            todo = []
        if todo:
            action = todo[0]
            arg = {"question": "Is there corroborating evidence for the main claim?"} if action.startswith("ask_") else {}
            if action == "search_news":
                arg = {"query": "price export ban shortage", "weeks_back": 4}
            return {"thought": f"scripted: check {action}", "action": action, "action_input": json.dumps(arg),
                    "final_answer": self._final(schema["properties"]["final_answer"], "")}
        return {"thought": "scripted: finish", "action": "finish", "action_input": "{}",
                "final_answer": self._final(schema["properties"]["final_answer"], user)}

    def _final(self, final_schema: dict, text: str) -> dict:
        props = final_schema["properties"]
        z = _numbers(text, "return_4w_z_vs_own_history")
        dep = _numbers(text, "rain_departure_pct")
        stances = _numbers(text, "stance")
        score = _numbers(text, "score")
        stance = 0.0
        if z:
            stance = float(np.clip(z[-1] / 3, -1, 1))
        elif dep:
            stance = float(np.clip(abs(np.mean(dep)) / 100 - 0.2, 0, 1))
        elif "distinct_sources" in text:
            stance = 0.3
        out = {}
        for key, spec in props.items():
            if key == "stance":
                out[key] = round(stance, 3)
            elif key == "risk_score":
                out[key] = round(float(np.clip((score[0] if score else 0.1) + 0.1 * sum(s > 0.5 for s in stances), 0, 1)), 3)
            elif key == "alert_action":
                out[key] = "raise" if stances and max(stances) > 0.6 else ("lower" if stances and max(stances) < -0.3 else "keep")
            elif spec.get("type") == "number":
                out[key] = 0.5
            elif spec.get("type") == "array":
                out[key] = []
            else:
                out[key] = "scripted answer (not a result)"
        return out
