"""Imbalance-aware metrics with block-bootstrap intervals (Sec 4.5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_curve

from .features import count_episodes


def recall_at_far(y, score, far: float) -> float:
    """Best recall with a false-alarm rate no higher than ``far``."""
    y = np.asarray(y, int)
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    fpr, tpr, _ = roc_curve(y, score)
    return float(tpr[fpr <= far].max())


def pr_auc(y, score) -> float:
    y = np.asarray(y, int)
    return float(average_precision_score(y, score)) if y.sum() else np.nan


def _week_positions(weeks: np.ndarray) -> list[np.ndarray]:
    """Row positions for each distinct week, in week order."""
    _, inverse, counts = np.unique(weeks, return_inverse=True, return_counts=True)
    return np.split(np.argsort(inverse, kind="stable"), np.cumsum(counts)[:-1])


def _block_indices(positions: list[np.ndarray], rng, block: int) -> np.ndarray:
    """Resample whole blocks of weeks, keeping autocorrelation and same-week rows together."""
    n = len(positions)
    starts = rng.integers(0, n, size=int(np.ceil(n / block)))
    chosen = np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]
    return np.concatenate([positions[c] for c in chosen])


def bootstrap_ci(metric, weeks, *arrays, n: int = 300, block: int = 8, seed: int = 42,
                 level: float = 0.90) -> tuple[float, float]:
    """Percentile interval of ``metric(*arrays)`` under a moving-block bootstrap of weeks."""
    positions = _week_positions(np.asarray(weeks))
    arrays = [np.asarray(a) for a in arrays]
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        idx = _block_indices(positions, rng, block)
        value = metric(*[a[idx] for a in arrays])
        if value is not None and not np.isnan(value):
            values.append(value)
    if len(values) < 20:
        return np.nan, np.nan
    tail = 100 * (1 - level) / 2
    return float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail))


def score_predictions(p: pd.DataFrame, far: float, ci: bool = False, boot: int = 300,
                      block: int = 8, seed: int = 42) -> dict:
    """Metrics for one group of predictions with known labels."""
    y, score, flag = p["y"].to_numpy(int), p["score"].to_numpy(float), p["flag"].to_numpy(bool)
    positives, flagged = int(y.sum()), int(flag.sum())
    negatives = len(y) - positives
    hits = int((flag & (y == 1)).sum())
    episodes = sum(count_episodes(g.sort_values("week")["y"]) for _, g in p.groupby("commodity"))
    row = {
        "rows": len(y), "positives": positives, "episodes": episodes, "base_rate": positives / len(y) if len(y) else np.nan,
        "pr_auc": pr_auc(y, score), "recall_at_far": recall_at_far(y, score, far),
        "precision": hits / flagged if flagged else np.nan,
        "recall": hits / positives if positives else np.nan,
        "false_alarm_rate": int((flag & (y == 0)).sum()) / negatives if negatives else np.nan,
        "accuracy": float((flag == (y == 1)).mean()) if len(y) else np.nan,
    }
    if p["prob"].notna().all() and len(y):
        row["brier"] = float(brier_score_loss(y, p["prob"].to_numpy()))
    if ci:
        weeks = p["week"].to_numpy()
        kw = dict(n=boot, block=block, seed=seed)
        row["pr_auc_lo"], row["pr_auc_hi"] = bootstrap_ci(pr_auc, weeks, y, score, **kw)
        row["recall_at_far_lo"], row["recall_at_far_hi"] = bootstrap_ci(
            lambda a, b: recall_at_far(a, b, far), weeks, y, score, **kw)
    return row
