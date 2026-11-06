"""Output tables, charts and the Markdown report."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import POLICY_EVENTS

SERIES = {"persistence": "#2a78d6", "price_only": "#eb6834", "no_agent": "#1baf7a", "multi_agent": "#eda100"}
METHODS = {"conformal_weighted": "#2a78d6", "conformal_unweighted": "#eb6834", "raw_probability": "#1baf7a"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def _axes_style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def lead_time_chart(metrics: pd.DataFrame, path) -> None:
    """Lead time vs reliability (Sec 4.4), with intervals where they were computed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor="#fcfcfb")
    panels = (("pr_auc", "PR-AUC"), ("recall_at_far", "Recall at the false-alarm target"))
    for ax, (metric, title) in zip(axes, panels):
        ax.set_facecolor("#fcfcfb")
        for name, color in SERIES.items():
            g = metrics[metrics["feature_set"] == name].sort_values("horizon")
            if g.empty:
                continue
            x, y = g["horizon"].to_numpy(), g[metric].to_numpy()
            if f"{metric}_lo" in g:
                ax.fill_between(x, g[f"{metric}_lo"], g[f"{metric}_hi"], color=color, alpha=0.10, linewidth=0)
            ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor="#fcfcfb",
                    markeredgewidth=1.5, label=name)
        if metric == "pr_auc":
            base = metrics.groupby("horizon")["base_rate"].mean()
            ax.plot(base.index, base.values, color=MUTED, linewidth=1, linestyle=(0, (3, 3)), label="base rate")
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlabel("Lead time k (weeks)", color=MUTED, fontsize=9)
        ax.set_xticks(sorted(metrics["horizon"].unique()))
        ax.set_ylim(0, 1)
        _axes_style(ax)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def coverage_chart(coverage: pd.DataFrame, path) -> None:
    """Actual vs nominal coverage per class, pooled over horizons by row count."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor="#fcfcfb", sharey=True)
    for ax, (label, title) in zip(axes, (("spike", "Spike weeks (miss control)"),
                                         ("no_spike", "Non-spike weeks (false-alarm control)"))):
        ax.set_facecolor("#fcfcfb")
        ax.plot([0.75, 1], [0.75, 1], color=MUTED, linewidth=1, linestyle=(0, (3, 3)), label="ideal")
        for method, color in METHODS.items():
            g = coverage[(coverage["class"] == label) & (coverage["method"] == method)]
            if g.empty:
                continue
            pooled = g.groupby("nominal").apply(lambda d: np.average(d["actual"], weights=d["rows"]),
                                                include_groups=False)
            ax.plot(pooled.index, pooled.values, color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor="#fcfcfb", markeredgewidth=1.5, label=method.replace("_", " "))
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlabel("Nominal coverage", color=MUTED, fontsize=9)
        ax.set_ylim(0, 1.02)
        _axes_style(ax)
    axes[0].set_ylabel("Actual coverage", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def md_table(df: pd.DataFrame, digits: int = 3) -> str:
    if df.empty:
        return "_No rows._\n"
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "n/a" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(fmt(v) for v in row) + " |\n" for row in df.itertuples(index=False))


def regime_annotations(preds: pd.DataFrame, lookback_weeks: int = 4) -> pd.DataFrame:
    """Policy events in the evaluated windows, and the highest alert before each (Sec 7)."""
    rank = {"LOW": 0, "WATCH": 1, "ELEVATED": 2, "HIGH": 3}
    names = {v: k for k, v in rank.items()}
    rows = []
    for date, commodity, label in POLICY_EVENTS:
        date = pd.Timestamp(date)
        g = preds[(preds["commodity"] == commodity) & (preds["week"] < date)
                  & (preds["week"] >= date - pd.Timedelta(weeks=lookback_weeks))]
        if g.empty:
            continue
        rows.append({"date": str(date.date()), "commodity": commodity, "event": label, "split": g["split"].iloc[0],
                     "highest_alert_prior_4w": names[int(g["alert"].map(rank).max())]})
    return pd.DataFrame(rows)


def write_outputs(out: Path, results: dict, synthetic: bool, cfg) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name in ("positive_counts", "coverage_log", "metrics", "sensitivity", "per_commodity", "coverage",
                 "joint_coverage", "alert_grades", "models", "predictions", "regimes", "crosscheck"):
        table = results.get(name)
        if isinstance(table, pd.DataFrame) and not table.empty:
            table.to_csv(out / f"{name}.csv", index=False)
    (out / "latest_alerts.json").write_text(json.dumps(results["alerts"], indent=2), encoding="utf-8")

    test = results["metrics"]
    primary = test[test["split"] == "test"]
    lead_time_chart(primary, out / "lead_time_vs_reliability.png")
    if not results["coverage"].empty:
        coverage_chart(results["coverage"], out / "coverage_actual_vs_nominal.png")

    (out / "report.md").write_text(_report(results, synthetic, cfg), encoding="utf-8")


def _report(r: dict, synthetic: bool, cfg) -> str:
    m = r["metrics"]
    keep = ["feature_set", "horizon", "rows", "positives", "episodes", "base_rate", "pr_auc", "pr_auc_lo", "pr_auc_hi",
            "recall_at_far", "recall_at_far_lo", "recall_at_far_hi", "precision", "recall", "false_alarm_rate"]
    keep = [c for c in keep if c in m]
    test = m[m["split"] == "test"][keep].sort_values(["horizon", "feature_set"])
    holdout = m[m["split"] == "holdout"][[c for c in keep if not c.endswith(("_lo", "_hi"))]].sort_values(["horizon", "feature_set"])

    lines = ["# Agricultural spike early warning: evaluation report\n"]
    if synthetic:
        lines.append("> **SYNTHETIC DATA.** These numbers show the pipeline runs and behaves correctly on "
                     "data with a planted signal. They are not findings about real markets and must not be cited.\n")
    agent_mode = r["agent_mode"]
    lines.append(f"Agent backend: **{agent_mode}**. Primary rule: **{cfg.label_rule}**. "
                 f"Horizons: {list(cfg.horizons)}. Test years: {list(cfg.test_years)}. "
                 f"False-alarm target: {cfg.false_alarm_rate:.0%}.\n")
    if agent_mode == "rule-based":
        lines.append("Rule-based agents only restate features the classifier already has, so the "
                     "`single_agent` and `multi_agent` rows do **not** measure the value of LLM reasoning. "
                     "Run with `--llm` for that comparison.\n")

    counts = r["positive_counts"].sort_values(["horizon", "commodity", "rule"])
    lines += ["## Positive counts in the training window (Sec 5.3)\n",
              f"Outcomes known before {cfg.validation_year}, before any fallback.\n", md_table(counts)]
    if r["notes"]:
        lines += ["\nFallbacks and drops. A commodity failing its rule uses `percentile` instead, so a rule's "
                  "rows below may include percentile labels for that commodity:\n"]
        lines += [f"- {n}" for n in dict.fromkeys(r["notes"])] + [""]

    lines += ["## Test results by horizon and ablation (Sec 4.5)\n",
              "`_lo`/`_hi` are 90% moving-block bootstrap intervals over weeks. "
              "Precision, recall and false-alarm rate use a threshold fixed on calibration data.\n",
              md_table(test), "\n![Lead time vs reliability](lead_time_vs_reliability.png)\n"]
    if not holdout.empty:
        lines += ["## Holdout year (Sec 5.1)\n", md_table(holdout)]

    if not r["coverage"].empty:
        cov = r["coverage"]
        view = cov[cov["class"] != "all"].sort_values(["horizon", "class", "nominal", "method"])
        lines += ["## Calibration: actual vs nominal coverage (Sec 4.3)\n",
                  f"Feature set `{r['coverage_set']}`. Few spikes in the test window make the spike rows imprecise, "
                  "so read them with their intervals (Sec 7).\n",
                  md_table(view), "\n![Coverage](coverage_actual_vs_nominal.png)\n",
                  "### All horizons covered jointly (Bonferroni)\n", md_table(r["joint_coverage"]),
                  "\n### Observed spike rate by alert grade\n", md_table(r["alert_grades"])]

    if not r["sensitivity"].empty:
        lines += ["\n## Label-rule sensitivity (Sec 5.3)\n", md_table(r["sensitivity"])]
    if not r["per_commodity"].empty:
        lines += ["\n## Per commodity\n", md_table(r["per_commodity"])]
    if isinstance(r.get("regimes"), pd.DataFrame) and not r["regimes"].empty:
        lines += ["\n## Policy events in evaluated windows (Sec 7)\n",
                  "Dates need checking against official notifications.\n", md_table(r["regimes"])]
    if isinstance(r.get("crosscheck"), pd.DataFrame) and not r["crosscheck"].empty:
        lines += ["\n## Price cross-check (Sec 6)\n", md_table(r["crosscheck"])]
    if r["alerts"]:
        latest = pd.DataFrame(r["alerts"]).drop(columns=["rationale"])
        lines += ["\n## Latest alerts\n", md_table(latest), "\nRationales are in `latest_alerts.json`. "
                  "p0 and p1 are conformal p-values, not spike probabilities.\n"]
    return "\n".join(lines)
