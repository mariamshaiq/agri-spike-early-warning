"""Score agent decisions against the classifier on the same crop-weeks.

Compares three systems on identical weeks: the classifier alone, the single agent
and the multi-agent system. Reports
  - ranking skill (PR-AUC) of the final alert (grade first, classifier score breaks ties)
    and of the agents' own risk score;
  - paired block-bootstrap intervals of the differences (same resamples for both systems);
  - what each alert grade was followed by, and what each action (raise/keep/lower) did;
  - spike episodes caught at ELEVATED or above, and how early;
  - agent behaviour from the trajectories: tool calls, which tools, follow-ups, failures.
Labels come from the classifier's predictions file, joined here after the run.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation import _block_indices, _week_positions, pr_auc
from .store import GRADES
from .tools import ALL_TOOLS

FOLLOWUP_TOOLS = ("ask_price_agent", "ask_weather_agent", "ask_news_agent")

RANK = {g: i for i, g in enumerate(GRADES)}


def _alert_score(grade: pd.Series, score: pd.Series) -> np.ndarray:
    s = score.astype(float).fillna(0).clip(0, 1).to_numpy()
    return grade.map(RANK).fillna(1).to_numpy(float) + 0.999 * s


def paired_diff(y, a, b, weeks, n=1000, block=8, seed=42) -> tuple[float, float, float, float]:
    """PR-AUC(a) - PR-AUC(b) with a 90% interval and the share of resamples where a <= b."""
    y, a, b = map(np.asarray, (y, a, b))
    pos = _week_positions(np.asarray(weeks))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = _block_indices(pos, rng, block)
        if y[idx].sum() == 0:
            continue
        diffs.append(pr_auc(y[idx], a[idx]) - pr_auc(y[idx], b[idx]))
    point = pr_auc(y, a) - pr_auc(y, b)
    if len(diffs) < 50:
        return point, np.nan, np.nan, np.nan
    d = np.array(diffs)
    return point, float(np.percentile(d, 5)), float(np.percentile(d, 95)), float((d <= 0).mean())


def _episodes(g: pd.DataFrame) -> list[pd.DataFrame]:
    g = g.sort_values("week")
    run_id = (g["y"] != g["y"].shift()).cumsum()
    return [e for _, e in g[g["y"] == 1].groupby(run_id[g["y"] == 1])]


def evaluate(decisions_path: str, predictions_path: str, out: str | None = None, boot: int = 1000) -> dict:
    d = pd.read_csv(decisions_path, parse_dates=["week"])
    p = pd.read_csv(predictions_path, parse_dates=["week"])
    keys = ["week", "commodity", "horizon"]
    labels = p[keys + ["y"]].drop_duplicates(keys)
    d = d.merge(labels, on=keys, how="left")
    d = d[d["y"].notna()].copy()
    d["y"] = d["y"].astype(int)

    systems = sorted(d["system"].unique())
    wide = d.pivot_table(index=keys, columns="system", values=["final_alert", "risk_score"], aggfunc="first")
    common = d.groupby(keys)["system"].nunique()
    common = common[common == len(systems)].index
    base = d[d["system"] == systems[0]].set_index(keys).loc[common].reset_index()
    y, weeks = base["y"].to_numpy(), base["week"].to_numpy()
    ranked = {"classifier": _alert_score(base["classifier_alert"], base["classifier_score"])}
    for s in systems:
        ranked[s] = _alert_score(wide.loc[common, ("final_alert", s)].reset_index(drop=True),
                                 base["classifier_score"].reset_index(drop=True))
    risk = {s: wide.loc[common, ("risk_score", s)].astype(float).fillna(0).to_numpy() for s in systems}

    rows = [{"system": "classifier", "ranking": "alert grade + score", "pr_auc": pr_auc(y, ranked["classifier"])},
            {"system": "classifier", "ranking": "score", "pr_auc": pr_auc(y, base["classifier_score"].to_numpy())}]
    for s in systems:
        rows.append({"system": s, "ranking": "final alert + classifier score", "pr_auc": pr_auc(y, ranked[s])})
        rows.append({"system": s, "ranking": "agent risk_score", "pr_auc": pr_auc(y, risk[s])})
    skill = pd.DataFrame(rows)
    skill.insert(2, "weeks", len(y))
    skill.insert(3, "spike_weeks", int(y.sum()))
    skill.insert(4, "base_rate", y.mean() if len(y) else np.nan)

    comparisons = []
    pairs = [(s, "classifier", ranked[s], ranked["classifier"]) for s in systems]
    if {"multi", "single"} <= set(systems):
        pairs.append(("multi", "single", ranked["multi"], ranked["single"]))
        pairs.append(("multi risk_score", "single risk_score", risk["multi"], risk["single"]))
    for a_name, b_name, a, b in pairs:
        point, lo, hi, p_le = paired_diff(y, a, b, weeks, n=boot)
        comparisons.append({"a": a_name, "b": b_name, "pr_auc_diff": point, "ci90_lo": lo, "ci90_hi": hi,
                            "share_resamples_a_not_better": p_le})
    comparisons = pd.DataFrame(comparisons)

    grade_rows = []
    for s in ["classifier"] + systems:
        sub = d[d["system"] == (systems[0] if s == "classifier" else s)]
        col = "classifier_alert" if s == "classifier" else "final_alert"
        for g in GRADES:
            hit = sub[sub[col] == g]
            grade_rows.append({"system": s, "alert": g, "weeks": len(hit),
                               "followed_by_spike": hit["y"].mean() if len(hit) else np.nan})
    grades = pd.DataFrame(grade_rows)

    actions = (d.groupby(["system", "applied_action"])
               .agg(weeks=("y", "size"), spike_rate=("y", "mean"), spikes=("y", "sum")).reset_index())

    ep_rows = []
    for s in ["classifier"] + systems:
        sub = d[d["system"] == (systems[0] if s == "classifier" else s)]
        col = "classifier_alert" if s == "classifier" else "final_alert"
        for commodity, g in sub.groupby("commodity"):
            for e in _episodes(g):
                warned = e[e[col].isin(["ELEVATED", "HIGH"])]
                ep_rows.append({"system": s, "commodity": commodity, "start": e["week"].min().date(),
                                "weeks": len(e), "caught": len(warned) > 0,
                                "warning_lead_weeks": len(e) - (e["week"] < warned["week"].min()).sum() if len(warned) else 0})
    episodes = pd.DataFrame(ep_rows)

    traj_path = Path(decisions_path).with_name("trajectories.jsonl")
    behaviour, tool_usage = _behaviour(traj_path, d)
    citations, unsupported = citation_check(traj_path)
    result = {"skill": skill, "comparisons": comparisons, "grades": grades, "actions": actions,
              "episodes": episodes, "behaviour": behaviour, "tool_usage": tool_usage,
              "citations": citations, "unsupported_citations": unsupported}
    if out:
        _write(Path(out), result)
    return result


def latest_records(traj_path: Path) -> list[dict]:
    """One trajectory record per crop-week and system: the last one written.

    trajectories.jsonl is append-only, so a week rerun with --retry-failed (or after an
    interrupted handoff) appears more than once; the last record is the one in decisions.csv.
    """
    latest: dict[tuple, dict] = {}
    with traj_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                latest[(rec["week"], rec["commodity"], rec["system"])] = rec
    return list(latest.values())


def _behaviour(traj_path: Path, d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_system = d.groupby("system").agg(runs=("week", "size"), llm_calls_mean=("llm_calls", "mean"),
                                         tool_calls_mean=("tool_calls", "mean"), failed_share=("failed", "mean"),
                                         followups_mean=("followups", "mean"),
                                         raised_share=("applied_action", lambda a: (a == "raise").mean()),
                                         lowered_share=("applied_action", lambda a: (a == "lower").mean())).reset_index()
    rows = []
    if traj_path.exists():
        usage: dict[tuple, Counter] = {}
        runs: Counter = Counter()
        for rec in latest_records(traj_path):
                runs[rec["system"]] += 1
                for t in rec["trajectories"]:
                    usage.setdefault((rec["system"], t["agent"]), Counter()).update(
                        s["action"] for s in t["steps"] if s["action"] != "finish")
        for (system, agent), c in sorted(usage.items()):
            for tool, n in sorted(c.items()):
                rows.append({"system": system, "agent": agent, "tool": tool, "calls": n,
                             "calls_per_crop_week": n / runs[system]})
    return per_system, pd.DataFrame(rows)


def citation_check(traj_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Do agents cite only tools they actually called? No LLM calls: reads trajectories.jsonl.

    An evidence item "cites" a tool if it names one. The citation is supported if that tool
    was called that crop-week by the same agent, or, for a follow-up answer, by the specialist
    it follows up (whose report it was shown). Unsupported citations are fabricated evidence.
    """
    rows = []
    if not traj_path.exists():
        return pd.DataFrame(), pd.DataFrame()
    names = list(ALL_TOOLS) + list(FOLLOWUP_TOOLS)
    for rec in latest_records(traj_path):
            called: dict[str, set] = {}
            for t in rec["trajectories"]:
                base = t["agent"].replace("_followup", "")
                ok = [s["action"] for s in t["steps"]
                      if s["action"] != "finish" and '"error"' not in (s.get("observation") or "")[:12]]
                called.setdefault(base, set()).update(ok)
                called.setdefault(t["agent"], set()).update(ok)
            for t in rec["trajectories"]:
                final = t.get("final") or {}
                items = final.get("evidence") or (final.get("corroborated_claims") if t["agent"] in ("coordinator", "single") else []) or []
                allowed = called.get(t["agent"], set()) | called.get(t["agent"].replace("_followup", ""), set())
                for item in items:
                    cited = [n for n in names if n in str(item)]
                    for tool in cited:
                        rows.append({"week": rec["week"], "commodity": rec["commodity"], "system": rec["system"],
                                     "agent": t["agent"], "tool": tool, "supported": tool in allowed,
                                     "evidence": str(item)[:200]})
                    if not cited:
                        rows.append({"week": rec["week"], "commodity": rec["commodity"], "system": rec["system"],
                                     "agent": t["agent"], "tool": "", "supported": np.nan, "evidence": str(item)[:200]})
    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail, detail
    cited = detail[detail["tool"] != ""]
    summary = detail.groupby(["system", "agent"]).agg(evidence_items=("evidence", "size"),
                                                      items_citing_a_tool=("tool", lambda t: (t != "").sum())).reset_index()
    if len(cited):
        sup = cited.groupby(["system", "agent"]).agg(citations=("supported", "size"),
                                                     unsupported=("supported", lambda v: int((~v.astype(bool)).sum()))).reset_index()
        summary = summary.merge(sup, on=["system", "agent"], how="left")
        summary["unsupported_share"] = summary["unsupported"] / summary["citations"]
    return summary, detail[detail["supported"] == False]  # noqa: E712


def _md(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_none_\n"
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def _write(out: Path, r: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for k, v in r.items():
        v.to_csv(out / f"agent_{k}.csv", index=False)
    text = ["# Agentic layer: evaluation\n",
            "Same crop-weeks for every system. Labels joined after the run from the predictions file.\n",
            "## Ranking skill (PR-AUC)\n", _md(r["skill"]),
            "## Paired differences (90% moving-block bootstrap, same resamples for both systems)\n",
            _md(r["comparisons"]),
            "## What each alert grade was followed by\n", _md(r["grades"]),
            "## What each action did\n", _md(r["actions"]),
            "## Spike episodes (caught = ELEVATED or HIGH during the episode)\n", _md(r["episodes"]),
            "## Agent behaviour\n", _md(r["behaviour"]),
            "## Tool use per agent (from trajectories.jsonl)\n", _md(r["tool_usage"]),
            "## Evidence faithfulness: do agents cite only tools they called?\n",
            "A citation is unsupported when the agent names a tool that neither it nor (for a follow-up) its "
            "specialist called successfully that crop-week.\n", _md(r["citations"]),
            "### Unsupported citations\n", _md(r["unsupported_citations"])]
    (out / "agent_report.md").write_text("\n".join(text), encoding="utf-8")
