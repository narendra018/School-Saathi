"""Training, evaluation and explanation of the early-warning models.

Models compared on the same hold-out set:
  * Rule-based weighted score (the transparent baseline used in the web app, not trained)
  * Logistic regression, random forest, gradient boosting (trained)
The simplest model within 0.01 cross-validated ROC-AUC of the best one is selected.
Scores prompt human review; they never decide anything about a child.
"""
import datetime as dt
import importlib.util
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HAS_SHAP = importlib.util.find_spec("shap") is not None  # imported only when a tree model needs it
FAST = os.environ.get("SCHOOLSAATHI_FAST") == "1"  # smaller search for small hosts

TARGET = "dropout_within_90_days"
LABELS = {
    "attendance_pct": "Attendance (%)",
    "consecutive_absences": "Consecutive absences",
    "attendance_drop_points": "Attendance drop (points)",
    "marks_latest_pct": "Latest marks (%)",
    "grades_declining": "Grades declining",
    "financial_support_needed": "Financial support needed",
    "migration_barrier": "Migration barrier",
    "engagement_concern": "Engagement concern",
    "health_or_distance_barrier": "Health or distance barrier",
    "three_month_attendance_decline": "3-month attendance decline",
    "weekday_absence_pattern": "Weekday absence pattern",
}
FEATURES = list(LABELS)
NUMERIC = ["attendance_pct", "consecutive_absences", "attendance_drop_points", "marks_latest_pct"]
ML_MODELS = {  # in order of preference when scores are close
    "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient boosting",
    "random_forest": "Random forest",
}
RULE_LABEL = "Rule-based weighted score"
RULE_THRESHOLD = 25  # Medium or High band counts as flagged
_EXPL = {}


def rule_points(X):
    """The same weights as the web app's explainable score, capped at 100."""
    p = (35 * (X.consecutive_absences >= 5) + 30 * (X.attendance_pct < 75)
         + 20 * (X.attendance_drop_points >= 20) + 10 * X.grades_declining
         + 5 * X.financial_support_needed + 5 * X.migration_barrier + 5 * X.engagement_concern
         + 5 * X.health_or_distance_barrier + 10 * X.three_month_attendance_decline
         + 5 * X.weekday_absence_pattern + 5 * (X.marks_latest_pct < 40))
    return np.minimum(p, 100).astype(float)


def synthetic_dataset(n=3000, seed=7):
    """SYNTHETIC data for testing the pipeline. Labels come from a made-up formula."""
    rng = np.random.default_rng(seed)
    att = np.clip(rng.normal(80, 14, n), 20, 100).round(1)
    low = att < 70
    consec = np.clip(rng.poisson(1.6, n) + low * rng.poisson(3, n), 0, 30)
    drop = np.clip(rng.normal(6, 9, n) + low * 8, 0, 60).round(1)
    marks = np.clip(rng.normal(58, 17, n) - low * 8, 5, 100).round(1)
    flag = lambda p: (rng.random(n) < p).astype(int)
    grades = flag(0.18 + 0.25 * (marks < 45))
    fin, mig, health = flag(0.12), flag(0.08), flag(0.05)
    eng = flag(0.10 + 0.15 * (marks < 45))
    trend = flag(0.15 + 0.35 * (att < 72))
    week = flag(0.06 + 0.10 * (att < 75))
    logit = (-5.6 + 0.055 * (100 - att) + 0.22 * consec + 0.04 * drop + 0.015 * (60 - marks)
             + 0.5 * grades + 0.7 * fin + 0.8 * mig + 0.6 * eng + 0.4 * health
             + 0.6 * trend + 0.4 * week + 0.9 * ((consec >= 5) & (att < 70))
             + rng.normal(0, 0.6, n))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"attendance_pct": att, "consecutive_absences": consec,
                         "attendance_drop_points": drop, "marks_latest_pct": marks,
                         "grades_declining": grades, "financial_support_needed": fin,
                         "migration_barrier": mig, "engagement_concern": eng,
                         "health_or_distance_barrier": health,
                         "three_month_attendance_decline": trend,
                         "weekday_absence_pattern": week, TARGET: y})


GRIDS = {
    "logistic_regression": {"m__C": [0.03, 0.1, 0.3, 1, 3, 10]},
    "gradient_boosting": {"n_estimators": [100, 200, 300], "max_depth": [2, 3, 4],
                          "learning_rate": [0.03, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0],
                          "min_samples_leaf": [5, 20, 50]},
    "random_forest": {"n_estimators": [200, 300], "max_depth": [4, 6, 8, None],
                      "min_samples_leaf": [3, 5, 10, 20], "max_features": ["sqrt", 0.5]},
}
N_ITER = {"logistic_regression": 6, "gradient_boosting": 6, "random_forest": 5}
if FAST:
    N_ITER = {"logistic_regression": 4, "gradient_boosting": 2, "random_forest": 2}
MIN_RECALL = 0.70  # a flag threshold must catch at least this share of dropouts


def _new(key):
    if key == "logistic_regression":
        return Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(max_iter=2000))])
    if key == "random_forest":
        return RandomForestClassifier(n_jobs=-1, random_state=42)
    return GradientBoostingClassifier(random_state=42)


def _tune(key, X, y, cv):
    """Hyper-parameter search on the training split only (the hold-out is never touched)."""
    s = RandomizedSearchCV(_new(key), GRIDS[key], n_iter=N_ITER[key], scoring="roc_auc", cv=cv,
                           random_state=42, n_jobs=1 if (FAST or key == "random_forest") else -1)
    s.fit(X, y)
    i = s.best_index_
    py = lambda v: v.item() if hasattr(v, "item") else v
    return (s.best_estimator_, float(s.cv_results_["mean_test_score"][i]),
            float(s.cv_results_["std_test_score"][i]),
            {k.split("__")[-1]: py(v) for k, v in s.best_params_.items()})


def _pick_threshold(y, p):
    """Fewest false alarms (best F1) among thresholds that still catch MIN_RECALL of dropouts."""
    y, rows = np.asarray(y), []
    for t in np.round(np.arange(0.02, 0.91, 0.01), 2):
        pred = p >= t
        if pred.sum():
            rows.append((float(t), recall_score(y, pred), f1_score(y, pred)))
    ok = [r for r in rows if r[1] >= MIN_RECALL] or rows
    return max(ok, key=lambda r: (r[2], r[0]))[0]


def _metrics(y, score, thr):
    pred = score >= thr
    return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score)}


def _round(d):
    return {k: None if v is None else round(float(v), 3) for k, v in d.items()}


def _curve(y, score, pts=60):
    f, t, _ = roc_curve(y, score)
    idx = np.unique(np.linspace(0, len(f) - 1, min(pts, len(f))).astype(int))
    return [[round(float(f[i]), 3), round(float(t[i]), 3)] for i in idx]


def proba(state, X):
    return state["models"][state["selected"]].predict_proba(X)[:, 1]


def contributions(state, X):
    """Per-feature contribution for each row, and its unit."""
    key, m = state["selected"], state["models"][state["selected"]]
    if key == "logistic_regression":
        return m.named_steps["m"].coef_[0] * m.named_steps["sc"].transform(X), "log-odds"
    if key not in _EXPL:
        import shap
        _EXPL[key] = shap.TreeExplainer(m)
    sv = _EXPL[key].shap_values(X)
    sv = sv[1] if isinstance(sv, list) else np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv, "log-odds" if key == "gradient_boosting" else "probability points"


def train_and_evaluate(df, source):
    X, y = df[FEATURES].astype(float), df[TARGET].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    models, rows, roc, thr = {}, [], {}, {}

    rp = rule_points(Xte).values
    rows.append({"key": "rule_based", "label": RULE_LABEL, "kind": "baseline",
                 "holdout": _round(_metrics(yte, rp, RULE_THRESHOLD)), "cv": None, "threshold": RULE_THRESHOLD,
                 "note": f"Not trained. Flags students scoring {RULE_THRESHOLD}+ points (Medium or High)."})
    roc["rule_based"] = _curve(yte, rp)

    for key, label in ML_MODELS.items():
        m, cvm, cvs, best = _tune(key, Xtr, ytr, skf)
        oof = cross_val_predict(m, Xtr, ytr, cv=skf, method="predict_proba")[:, 1]
        thr[key], models[key] = _pick_threshold(ytr, oof), m
        p = m.predict_proba(Xte)[:, 1]
        rows.append({"key": key, "label": label, "kind": "ml", "threshold": thr[key], "params": best,
                     "holdout": _round(_metrics(yte, p, thr[key])),
                     "cv": _round({"roc_auc_mean": cvm, "roc_auc_std": cvs}),
                     "note": f"Tuned. Flags students with a score of {thr[key]:.2f} or more, chosen on training data to catch at least {int(MIN_RECALL * 100)}% of dropouts."})
        roc[key] = _curve(yte, p)

    usable = [r for r in rows if r["kind"] == "ml" and (HAS_SHAP or r["key"] == "logistic_regression")]
    best_auc = max(r["cv"]["roc_auc_mean"] for r in usable)
    pick = next(k for k in ML_MODELS if any(r["key"] == k and r["cv"]["roc_auc_mean"] >= best_auc - 0.01 for r in usable))
    for r in rows:
        r["selected"] = r["key"] == pick

    state = {"selected": pick, "models": models, "thresholds": thr, "flag_threshold": thr[pick],
             "trained_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
             "data_source": source, "rows": int(len(df))}
    _EXPL.clear()
    tn, fp, fn, tp = confusion_matrix(yte, proba(state, Xte) >= thr[pick]).ravel()
    contrib, unit = contributions(state, Xte.iloc[:200])
    imp = sorted(({"feature": f, "label": LABELS[f], "value": round(float(v), 3)}
                  for f, v in zip(FEATURES, np.abs(contrib).mean(axis=0))), key=lambda d: -d["value"])
    state["evaluation"] = {
        "data_source": source, "rows": int(len(df)), "positive_rate": round(float(y.mean()), 3),
        "holdout_rows": int(len(yte)), "trained_at": state["trained_at"],
        "majority_accuracy": round(float(1 - yte.mean()), 3), "flag_threshold": thr[pick],
        "selected": pick, "selected_label": ML_MODELS[pick], "models": rows, "roc": roc,
        "confusion": {"model": ML_MODELS[pick], "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "importance": imp, "importance_unit": unit,
        "importance_method": "Mean absolute contribution (exact linear terms)" if pick == "logistic_regression" else "Mean absolute SHAP value",
        "notes": ["Hyper-parameters and flag thresholds were chosen on the training split only; the 20% hold-out was never used for tuning.",
                  "The cross-validated AUC was also used to tune, so it is slightly optimistic. The hold-out figures are the fair ones.",
                  "Scores are model outputs fitted to the training data, not verified probabilities for real children.",
                  "For real data, split by time or by school and check errors across groups before any pilot."]}
    return state
