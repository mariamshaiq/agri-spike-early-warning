"""Calibrated-uncertainty layer (Sec 4.3).

Weighted, class-conditional split conformal classification. Time series break
exchangeability, so calibration points are weighted by recency (the non-exchangeable
approach that [9], [12] build on), and coverage is always checked empirically.

Each class has its own calibration scores because spikes are rare. This gives the
two error rates a decision-maker trades off:

    p0 small: the week looks unlike normal weeks. P(p0 <= a | no spike) is about a,
              so a bounds the false-alarm rate among non-spike weeks.
    p1 small: the week looks unlike past spikes. P(p1 <= a | spike) is about a,
              so a bounds the miss rate among spikes.

These are p-values, not probabilities that a spike will happen. With few
calibration spikes p1 cannot go below 1/(n_spikes + 1), and the spike class then
stays in every prediction set: the method declines to rule a spike out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HIGH, ELEVATED, WATCH, LOW = "HIGH", "ELEVATED", "WATCH", "LOW"
ALERT_ORDER = (HIGH, ELEVATED, WATCH, LOW)


@dataclass
class WeightedMondrianConformal:
    """Conformal p-values per class. ``decay=1`` gives standard unweighted split conformal."""

    decay: float = 0.995

    def fit(self, scores, labels, weeks) -> "WeightedMondrianConformal":
        scores, labels = np.asarray(scores, float), np.asarray(labels, int)
        weeks = pd.to_datetime(pd.Series(weeks)).to_numpy()
        # Nonconformity: high score is strange for "no spike", low score for "spike".
        self._cal = {0: (scores[labels == 0], weeks[labels == 0]),
                     1: (-scores[labels == 1], weeks[labels == 1])}
        self.n_negative, self.n_positive = int((labels == 0).sum()), int((labels == 1).sum())
        return self

    def _p(self, nonconformity: np.ndarray, weeks: np.ndarray, y: int) -> np.ndarray:
        cal_scores, cal_weeks = self._cal[y]
        if cal_scores.size == 0:
            return np.ones_like(nonconformity)
        age = (weeks[:, None] - cal_weeks[None, :]) / np.timedelta64(7, "D")
        weight = self.decay ** np.maximum(age, 0)
        at_least = (cal_scores[None, :] >= nonconformity[:, None]) * weight
        # The test point itself counts with weight 1, which keeps the p-value valid.
        return (at_least.sum(axis=1) + 1.0) / (weight.sum(axis=1) + 1.0)

    def p_values(self, scores, weeks) -> tuple[np.ndarray, np.ndarray]:
        scores = np.asarray(scores, float)
        weeks = pd.to_datetime(pd.Series(weeks)).to_numpy()
        return self._p(scores, weeks, 0), self._p(-scores, weeks, 1)


def grade_alert(p0: float, p1: float, high: float = 0.10, elevated: float = 0.20) -> str:
    """Map p-values to a graded alert.

    HIGH      "no spike" rejected at the 10% level, "spike" still plausible
    ELEVATED  the same at the 20% level
    LOW       "spike" rejected at the 20% level, "no spike" still plausible
    WATCH     both plausible (uninformative), or both rejected (unlike anything in calibration)
    """
    if p0 <= high and p1 > high:
        return HIGH
    if p0 <= elevated and p1 > elevated:
        return ELEVATED
    if p1 <= elevated and p0 > elevated:
        return LOW
    return WATCH


def covered(y, p0, p1, level: float) -> np.ndarray:
    """Whether the true class is in the prediction set at confidence ``level``."""
    alpha = 1 - level
    y = np.asarray(y, int)
    return np.where(y == 1, np.asarray(p1) > alpha, np.asarray(p0) > alpha)


def raw_covered(y, prob, level: float) -> np.ndarray:
    """Same check with no conformal layer: take the model's probabilities at face value."""
    alpha = 1 - level
    y, prob = np.asarray(y, int), np.asarray(prob, float)
    return np.where(y == 1, prob > alpha, (1 - prob) > alpha)
