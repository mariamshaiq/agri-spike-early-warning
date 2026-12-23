"""Run the multi-agent system and the single-agent baseline over a set of crop-weeks.

Writes, in the output folder:
  decisions.csv      one row per crop-week per system (multi, single): action, final alert, risk
  trajectories.jsonl every thought, tool call and observation, per crop-week per system
  llm_cache/         every LLM answer, so reruns are free and identical

The run is resumable: crop-weeks already in decisions.csv are skipped, and an
interrupted crop-week replays its cached steps. A daily-limit error stops the
run cleanly; run the same command again the next day.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import pandas as pd

from .agents import MultiAgentSystem, SingleAgentSystem, finalize
from .store import Context, DataStore

log = logging.getLogger(__name__)

COLUMNS = ["week", "commodity", "split", "horizon", "system", "classifier_score", "classifier_alert",
           "applied_action", "final_alert", "alert_action", "risk_score", "confidence", "failed", "followups",
           "llm_calls", "tool_calls", "specialist_stances", "rationale", "corroborated_claims", "discounted_claims"]


def make_backend(name: str, model: str | None, out: Path, seed: int = 42, offline: bool = False):
    from ..llm import (DEFAULT_MODEL, GEMINI_DEFAULT_MODEL, GROQ_DEFAULT_MODEL, MISTRAL_DEFAULT_MODEL,
                       OLLAMA_DEFAULT_MODEL, AnthropicBackend, CachedBackend, GeminiBackend, GroqBackend,
                       MistralBackend, OfflineBackend, OllamaBackend)
    from .scripted import ScriptedBackend

    if name == "scripted":
        return CachedBackend(ScriptedBackend(), out / "llm_cache", "scripted"), "scripted (smoke test, not a result)"
    defaults = {"gemini": GEMINI_DEFAULT_MODEL, "mistral": MISTRAL_DEFAULT_MODEL, "ollama": OLLAMA_DEFAULT_MODEL,
                "groq": GROQ_DEFAULT_MODEL, "anthropic": DEFAULT_MODEL}
    model = model or defaults[name]
    if offline:
        inner = OfflineBackend()
    else:
        inner = {"gemini": lambda: GeminiBackend(model=model, seed=seed),
                 "groq": lambda: GroqBackend(model=model, seed=seed),
                 "mistral": lambda: MistralBackend(model=model, seed=seed),
                 "ollama": lambda: OllamaBackend(model=model, seed=seed),
                 "anthropic": lambda: AnthropicBackend(model=model)}[name]()
    return CachedBackend(inner, out / "llm_cache", f"{name}:{model}"), f"{name}:{model}"


def select_weeks(store: DataStore, splits: list[str], commodities: list[str], horizon: int,
                 years: list[int] | None = None, only_flagged: bool = False, limit: int = 0,
                 sample: int = 0, seed: int = 42) -> pd.DataFrame:
    if store.predictions is None:
        raise SystemExit("Pass --predictions (a predictions.csv from a pipeline run): the agents act on the "
                         "classifier's alerts and the weeks to judge come from it.")
    p = store.predictions
    p = p[(p["horizon"] == horizon) & p["split"].isin(splits) & p["commodity"].isin(commodities)]
    if years:
        p = p[p["week"].dt.year.isin(years)]
    if only_flagged:
        p = p[p["alert"] != "LOW"]
    if sample and sample < len(p):
        # Seeded random sample across the whole period, so a small pilot is not just the first weeks.
        p = p.sample(frac=1, random_state=seed).head(sample)  # nested: a larger N keeps the smaller sample
    p = p.sort_values(["week", "commodity"])
    return (p.head(limit) if limit else p)[["week", "commodity", "split", "alert", "score"]].reset_index(drop=True)


def run(store: DataStore, backend, out: Path, weeks: pd.DataFrame, horizon: int, systems: list[str],
        budgets: dict, retry_failed: bool = False) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    dec_path, traj_path = out / "decisions.csv", out / "trajectories.jsonl"
    done = pd.read_csv(dec_path, parse_dates=["week"]) if dec_path.exists() else pd.DataFrame()
    if retry_failed and len(done):
        done = done[~done["failed"].astype(bool)]
        done.to_csv(dec_path, index=False)
    seen = set(zip(done["week"], done["commodity"], done["system"])) if len(done) else set()

    makers = {"multi": lambda: MultiAgentSystem(backend, budgets["specialist"], budgets["followup"], budgets["coordinator"]),
              "single": lambda: SingleAgentSystem(backend, budgets["single"])}
    engines = {s: makers[s]() for s in systems}
    todo = [(r, s) for r in weeks.itertuples() for s in systems if (r.week, r.commodity, s) not in seen]
    log.info("%d crop-weeks x %d systems selected; %d runs to do (%d already done)",
             len(weeks), len(systems), len(todo), len(weeks) * len(systems) - len(todo))

    t0 = time.monotonic()
    try:
        for n, (r, system) in enumerate(todo, 1):
            ctx = Context(r.commodity, pd.Timestamp(r.week), horizon)
            calls0 = getattr(backend, "misses", 0) + getattr(backend, "hits", 0)
            decision, trajectories = engines[system].run(store, ctx)
            decision = finalize(decision, r.alert)
            calls = getattr(backend, "misses", 0) + getattr(backend, "hits", 0) - calls0
            row = {"week": r.week, "commodity": r.commodity, "split": r.split, "horizon": horizon, "system": system,
                   "classifier_score": r.score, "llm_calls": calls,
                   "tool_calls": sum(len(t.tool_calls()) for t in trajectories),
                   **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in decision.items()}}
            pd.DataFrame([row]).reindex(columns=COLUMNS).to_csv(dec_path, mode="a", header=not dec_path.exists(), index=False)
            with traj_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"week": str(pd.Timestamp(r.week).date()), "commodity": r.commodity,
                                    "system": system, "decision": decision,
                                    "trajectories": [t.as_dict() for t in trajectories]}, default=str) + "\n")
            if n % 10 == 0 or n == len(todo):
                log.info("%d/%d runs done (%.0f s); LLM calls this session: %d new, %d cached",
                         n, len(todo), time.monotonic() - t0, getattr(backend, "misses", 0), getattr(backend, "hits", 0))
    except RuntimeError as exc:
        log.error("Stopped: %s", exc)
        log.error("Everything so far is saved. Run the same command again (same --out) to continue.")
    return pd.read_csv(dec_path, parse_dates=["week"]) if dec_path.exists() else pd.DataFrame()
