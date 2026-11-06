"""Spike classifier, walk-forward evaluation and ablations (Sec 4.2, 4.5, 5.4)."""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .conformal import ALERT_ORDER, WeightedMondrianConformal, covered, grade_alert, raw_covered
from .config import Config
from .evaluation import bootstrap_ci, score_predictions
from .features import feature_sets, positive_counts, resolve_rules, spike_labels

log = logging.getLogger(__name__)

PERSISTENCE = "persistence"
DEFAULT_MODEL = "logit_c0.1"


def make_model(name: str, seed: int):
    """Scaler and imputer sit inside the pipeline, so they are fit on training rows only."""
    if name.startswith("logit_c"):
        estimator = LogisticRegression(C=float(name[7:]), max_iter=2000)
    elif name == "gbm":
        estimator = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                                   l2_regularization=1.0, random_state=seed)
    else:
        raise ValueError(name)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


CANDIDATES = ("logit_c0.01", "logit_c0.1", "logit_c1", "gbm")


@dataclass
class Fold:
    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame


def split_fold(df: pd.DataFrame, k: int, as_of: pd.Timestamp, end: pd.Timestamp, calibration_weeks: int) -> Fold:
    """Train / calibrate / test around ``as_of``, purged so label windows never overlap.

    Only rows whose k-week outcome is complete before ``as_of`` may be used.
    Calibration is the final block of those rows, and training rows' outcomes must
    finish before calibration starts (Sec 5.4).
    """
    horizon = pd.Timedelta(weeks=k)
    history = df[df["week"] + horizon < as_of]
    if history.empty:
        return Fold(history, history, df[(df["week"] >= as_of) & (df["week"] < end)])
    cal_start = history["week"].max() - pd.Timedelta(weeks=calibration_weeks - 1)
    return Fold(train=history[history["week"] + horizon < cal_start],
                calibration=history[history["week"] >= cal_start],
                test=df[(df["week"] >= as_of) & (df["week"] < end)])


def _labelled(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["y"].notna()]


def _fit(model_name: str, train: pd.DataFrame, features: list[str], seed: int):
    train = _labelled(train)
    if train["y"].nunique() < 2:
        return None
    model = make_model(model_name, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # all-NaN columns are dropped by the imputer
        model.fit(train[features], train["y"].astype(int))
    return model


def _prob(model, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return model.predict_proba(frame[features])[:, 1]


def run_fold(df: pd.DataFrame, k: int, rules: dict, as_of: pd.Timestamp, end: pd.Timestamp, split: str,
             features: list[str] | None, model_name: str, cfg: Config) -> pd.DataFrame | None:
    """Fit on one fold and score its test window. ``features=None`` is persistence."""
    labelled = df[df["commodity"].isin(rules)].copy()
    labelled["y"] = spike_labels(labelled, k, rules, as_of, cfg)
    fold = split_fold(labelled, k, as_of, end, cfg.calibration_weeks)
    if fold.test.empty:
        return None
    calibration = _labelled(fold.calibration)
    if calibration["y"].nunique() < 2:
        log.warning("%s k=%d: calibration lacks both classes, fold skipped", split, k)
        return None

    if features is None:
        score_of = lambda f: f[f"trail_{k}"].fillna(0.0).to_numpy()
        prob_of = lambda f: np.full(len(f), np.nan)
    else:
        model = _fit(model_name, fold.train, features, cfg.seed)
        if model is None:
            log.warning("%s k=%d: training lacks both classes, fold skipped", split, k)
            return None
        score_of = prob_of = lambda f: _prob(model, f, features)

    cal_scores, test_scores = score_of(calibration), score_of(fold.test)
    # Operating point: false-alarm target applied to calibration non-spike weeks.
    negatives = cal_scores[calibration["y"].to_numpy() == 0]
    threshold = float(np.quantile(negatives, 1 - cfg.false_alarm_rate))

    weighted = WeightedMondrianConformal(cfg.conformal_decay).fit(cal_scores, calibration["y"], calibration["week"])
    plain = WeightedMondrianConformal(1.0).fit(cal_scores, calibration["y"], calibration["week"])
    p0, p1 = weighted.p_values(test_scores, fold.test["week"])
    p0_plain, p1_plain = plain.p_values(test_scores, fold.test["week"])

    return pd.DataFrame({
        "week": fold.test["week"].to_numpy(), "commodity": fold.test["commodity"].to_numpy(),
        "horizon": k, "split": split, "y": fold.test["y"].to_numpy(),
        "score": test_scores, "prob": prob_of(fold.test), "flag": test_scores >= threshold,
        "p0": p0, "p1": p1, "p0_plain": p0_plain, "p1_plain": p1_plain,
        "alert": [grade_alert(a, b, cfg.high_alert_level, cfg.elevated_alert_level) for a, b in zip(p0, p1)],
        "n_train": len(_labelled(fold.train)), "n_cal": len(calibration), "cal_positives": weighted.n_positive,
    })


def select_model(df: pd.DataFrame, k: int, rules: dict, features: list[str], cfg: Config) -> str:
    """Pick the classifier on the validation year only (Sec 5.4)."""
    as_of = pd.Timestamp(f"{cfg.validation_year}-01-01")
    labelled = df[df["commodity"].isin(rules)].copy()
    labelled["y"] = spike_labels(labelled, k, rules, as_of, cfg)
    fold = split_fold(labelled, k, as_of, pd.Timestamp(f"{cfg.validation_year + 1}-01-01"), cfg.calibration_weeks)
    valid = _labelled(fold.test)
    if valid.empty or valid["y"].sum() == 0:
        return DEFAULT_MODEL
    best, best_score = DEFAULT_MODEL, -1.0
    for name in CANDIDATES:
        model = _fit(name, fold.train, features, cfg.seed)
        if model is None:
            continue
        score = average_precision_score(valid["y"].astype(int), _prob(model, valid, features))
        if score > best_score + 1e-9:
            best, best_score = name, score
    return best


def _folds(df: pd.DataFrame, cfg: Config):
    last = df["week"].max()
    plan = [("validation", cfg.validation_year)] + [("test", y) for y in cfg.test_years] + \
           [("holdout", cfg.holdout_year)]
    for split, year in plan:
        as_of = pd.Timestamp(f"{year}-01-01")
        if as_of <= last:
            yield split, as_of, pd.Timestamp(f"{year + 1}-01-01")


def run_rule(df: pd.DataFrame, rule: str, counts: pd.DataFrame, cfg: Config):
    """Run every ablation for one label rule. Returns predictions, chosen models, notes."""
    sets = feature_sets(df)
    all_preds, chosen, all_notes = [], [], []
    for k in cfg.horizons:
        rules, notes = resolve_rules(counts, rule, k, cfg)
        all_notes += notes
        if not rules:
            continue
        for name, features in {PERSISTENCE: None, **sets}.items():
            model_name = "none" if features is None else select_model(df, k, rules, features, cfg)
            chosen.append({"rule": rule, "horizon": k, "feature_set": name, "model": model_name})
            for split, as_of, end in _folds(df, cfg):
                preds = run_fold(df, k, rules, as_of, end, split, features, model_name, cfg)
                if preds is not None:
                    all_preds.append(preds.assign(rule=rule, feature_set=name, model=model_name))
    return (pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame(),
            pd.DataFrame(chosen), all_notes)


def metrics_table(preds: pd.DataFrame, cfg: Config, ci_rule: str | None = None) -> pd.DataFrame:
    rows = []
    known = preds[preds["y"].notna()]
    for (rule, name, k, split), g in known.groupby(["rule", "feature_set", "horizon", "split"]):
        ci = rule == ci_rule and split == "test"
        rows.append({"rule": rule, "feature_set": name, "horizon": k, "split": split,
                     **score_predictions(g, cfg.false_alarm_rate, ci=ci, boot=cfg.bootstrap_samples,
                                         block=cfg.bootstrap_block_weeks, seed=cfg.seed)})
    return pd.DataFrame(rows)


def coverage_table(preds: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Actual vs nominal coverage: conformal against the model alone (Sec 4.3, 4.5)."""
    known = preds[preds["y"].notna()]
    rows = []
    for k, g in known.groupby("horizon"):
        y = g["y"].to_numpy(int)
        weeks = g["week"].to_numpy()
        for level in cfg.coverage_levels:
            methods = {"conformal_weighted": covered(y, g["p0"], g["p1"], level),
                       "conformal_unweighted": covered(y, g["p0_plain"], g["p1_plain"], level),
                       "raw_probability": raw_covered(y, g["prob"], level)}
            for method, hit in methods.items():
                for label, mask in (("all", np.ones(len(y), bool)), ("spike", y == 1), ("no_spike", y == 0)):
                    if not mask.any():
                        continue
                    lo, hi = bootstrap_ci(lambda h: h.mean() if h.size else np.nan, weeks[mask], hit[mask],
                                          n=cfg.bootstrap_samples, block=cfg.bootstrap_block_weeks, seed=cfg.seed)
                    rows.append({"horizon": k, "method": method, "class": label, "nominal": level,
                                 "actual": float(hit[mask].mean()), "ci_lo": lo, "ci_hi": hi, "rows": int(mask.sum())})
    return pd.DataFrame(rows)


def joint_coverage(preds: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """All horizons covered at once, using a Bonferroni split of alpha across horizons."""
    known = preds[preds["y"].notna()]
    n_h = known["horizon"].nunique()
    rows = []
    for level in cfg.coverage_levels:
        adjusted = 1 - (1 - level) / max(n_h, 1)
        hit = known.assign(hit=covered(known["y"], known["p0"], known["p1"], adjusted))
        grouped = hit.groupby(["commodity", "week"]).agg(hit=("hit", "all"), n=("hit", "size"))
        complete = grouped[grouped["n"] == n_h]
        rows.append({"nominal": level, "actual": float(complete["hit"].mean()) if len(complete) else np.nan,
                     "weeks": len(complete), "horizons": n_h})
    return pd.DataFrame(rows)


def alert_table(preds: pd.DataFrame) -> pd.DataFrame:
    """Observed spike rate per alert grade. Higher grades should mean more spikes."""
    known = preds[preds["y"].notna()]
    table = known.groupby(["horizon", "alert"]).agg(weeks=("y", "size"), spikes=("y", "sum"), spike_rate=("y", "mean")).reset_index()
    table["alert"] = pd.Categorical(table["alert"], ALERT_ORDER, ordered=True)
    return table.sort_values(["horizon", "alert"]).reset_index(drop=True)


def latest_alerts(df: pd.DataFrame, rule: str, counts: pd.DataFrame, chosen: pd.DataFrame, feature_set: str,
                  cfg: Config) -> list[dict]:
    """Alerts for the newest week in the data, from models using all completed outcomes."""
    features = feature_sets(df)[feature_set]
    as_of = df["week"].max()
    alerts = []
    for k in cfg.horizons:
        rules, _ = resolve_rules(counts, rule, k, cfg)
        match = chosen[(chosen["horizon"] == k) & (chosen["feature_set"] == feature_set)]
        if match.empty or not rules:
            continue
        preds = run_fold(df, k, rules, as_of, as_of + pd.Timedelta(days=1), "live", features, match.iloc[0]["model"], cfg)
        if preds is None:
            continue
        info = df[df["week"] == as_of].set_index("commodity")
        for p in preds.itertuples():
            row = info.loc[p.commodity]
            alerts.append({
                "week": str(pd.Timestamp(p.week).date()), "commodity": p.commodity, "horizon_weeks": k,
                "alert": p.alert, "model_probability": round(float(p.prob), 4),
                "false_alarm_level_p0": round(float(p.p0), 4), "spike_plausibility_p1": round(float(p.p1), 4),
                "rationale": str(row.get("rationale", "")),
            })
    return alerts


def label_counts(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Positive counts in the 2015-2022 training window, used to decide fallbacks (Sec 5.3)."""
    return positive_counts(df, cfg, pd.Timestamp(f"{cfg.validation_year}-01-01"))
