# rhr_recovery_pipeline.py
# End-to-end pipeline for:
# 1) defining recovery metrics
# 2) leakage-safe feature set
# 3) regression + classification models
# 4) group-aware evaluation (by event_id)
# 5) permutation importance

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    roc_auc_score, accuracy_score, precision_recall_fscore_support
)
from sklearn.inspection import permutation_importance


# -----------------------------
# Config
# -----------------------------
@dataclass
class Paths:
    data_dir: Path
    stop_to_start_csv: str = "s1_stop_to_start.csv"
    summaries_csv: str = "s1_summaries.csv"
    laps_csv: str = "s1_laps_summary.csv" 


# -----------------------------
# Loading
# -----------------------------
def load_rhr_tables(paths: Paths) -> Dict[str, pd.DataFrame]:
    d = paths.data_dir
    stop_to_start = pd.read_csv(d / paths.stop_to_start_csv)
    summaries = pd.read_csv(d / paths.summaries_csv)
    # laps are optional; only load if present
    laps_path = d / paths.laps_csv
    laps = pd.read_csv(laps_path) if laps_path.exists() else None
    return {"stop_to_start": stop_to_start, "summaries": summaries, "laps": laps}


# -----------------------------
# Dataset construction
# -----------------------------
def build_recovery_dataset(
    stop_to_start: pd.DataFrame,
    summaries: Optional[pd.DataFrame] = None,
    poor_q: float = 0.20,
) -> pd.DataFrame:
    df = stop_to_start.copy()

    # Parse timestamps (robust to mixed formats)
    for c in ["timestamp_stop", "timestamp_start", "datetime_ts"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce", utc=True)

    # Core labels
    df["hr_drop"] = df["heart_rate_stop"] - df["heart_rate_start"]
    df["recovery_rate"] = df["hr_drop"] / df["rest_time"].replace(0, np.nan)

    # Basic cleaning: keep plausible rows
    df = df[
        (df["rest_time"].notna()) &
        (df["rest_time"] > 0) &
        (df["heart_rate_stop"].between(40, 220, inclusive="both")) &
        (df["heart_rate_start"].between(40, 220, inclusive="both")) &
        (df["hr_drop"].between(-30, 180, inclusive="both"))  # allow small negatives but cap extremes
    ].copy()

    # Classification label: bottom quantile of recovery_rate
    thresh = df["recovery_rate"].quantile(poor_q)
    df["poor_recovery"] = (df["recovery_rate"] <= thresh).astype(int)

    # Optional join for safe context (keep minimal; avoid likely-leaky aggregates)
    if summaries is not None:
        safe_cols = [c for c in ["event_id", "timezone", "timestamp_start_run", "timestamp_end_run", "datetime_ts"] if c in summaries.columns]
        summ = summaries[safe_cols].copy()
        for c in ["timestamp_start_run", "timestamp_end_run", "datetime_ts"]:
            if c in summ.columns:
                summ[c] = pd.to_datetime(summ[c], errors="coerce", utc=True)
        df = df.merge(summ, on="event_id", how="left", suffixes=("", "_run"))

    return df


# -----------------------------
# Feature selection (leakage-safe)
# -----------------------------
def select_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    # Only use columns that are available at (or before) the stop.
    # Avoid avg_* columns that may include post-stop information unless you verify otherwise.
    candidate_cols = []

    # Context at stop/start
    for c in [
        "rest_time",
        "heart_rate_stop", "speed_stop", "cadence_stop", "distance_stop", "altitude_stop", "temp_at_stop",
        "heart_rate_start", "speed_start", "cadence_start", "distance_start", "altitude_start", "temp_at_start",
        "time_since_last_start", "total_running_time", "time_elapsed"
    ]:
        if c in df.columns:
            candidate_cols.append(c)

    # Past-window features (pre-stop history)
    prefixes = [
        "heart_rate_past_", "speed_past_", "total_time_spent_running_past_", "altitude_change_past_"
    ]
    candidate_cols += [c for c in df.columns if any(c.startswith(p) for p in prefixes)]

    # Drop obvious non-features/IDs/timestamps
    drop_cols = set([
        "event_id", "timestamp_stop", "timestamp_start", "datetime_ts", "timezone",
        "hr_drop", "recovery_rate", "poor_recovery"
    ])
    feature_cols = [c for c in candidate_cols if c not in drop_cols]

    X = df[feature_cols].copy()
    return X, feature_cols


def make_preprocessor(feature_cols: List[str], scale: bool) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler() if scale else "passthrough"),
    ])
    return ColumnTransformer(
        transformers=[("num", num_pipe, feature_cols)],
        remainder="drop"
    )


# -----------------------------
# Group-aware evaluation
# -----------------------------
def group_cv_regression(
    df: pd.DataFrame,
    feature_cols: List[str],
    model_name: str = "ridge",
    n_splits: int = 5
) -> Dict[str, float]:
    X = df[feature_cols]
    y = df["recovery_rate"].values
    groups = df["event_id"].values

    if model_name == "ridge":
        model = Ridge(alpha=1.0, random_state=0)
        pre = make_preprocessor(feature_cols, scale=True)
    elif model_name == "gbr":
        model = GradientBoostingRegressor(random_state=0)
        pre = make_preprocessor(feature_cols, scale=False)
    else:
        raise ValueError("model_name must be 'ridge' or 'gbr'")

    pipe = Pipeline([("pre", pre), ("model", model)])

    oof = np.full(len(df), np.nan)
    gkf = GroupKFold(n_splits=n_splits)
    for tr, te in gkf.split(X, y, groups):
        pipe.fit(X.iloc[tr], y[tr])
        oof[te] = pipe.predict(X.iloc[te])

    mae = mean_absolute_error(y, oof)
    rmse = float(np.sqrt(mean_squared_error(y, oof)))
    r2 = r2_score(y, oof)
    return {"mae": mae, "rmse": rmse, "r2": r2}


def group_cv_classification(
    df: pd.DataFrame,
    feature_cols: List[str],
    model_name: str = "logreg",
    n_splits: int = 5
) -> Dict[str, float]:
    X = df[feature_cols]
    y = df["poor_recovery"].values
    groups = df["event_id"].values

    if model_name == "logreg":
        model = LogisticRegression(max_iter=500, class_weight="balanced")
        pre = make_preprocessor(feature_cols, scale=True)
    elif model_name == "gbc":
        model = GradientBoostingClassifier(random_state=0)
        pre = make_preprocessor(feature_cols, scale=False)
    else:
        raise ValueError("model_name must be 'logreg' or 'gbc'")

    pipe = Pipeline([("pre", pre), ("model", model)])

    oof_proba = np.full(len(df), np.nan)
    oof_pred = np.full(len(df), np.nan)

    gkf = GroupKFold(n_splits=n_splits)
    for tr, te in gkf.split(X, y, groups):
        pipe.fit(X.iloc[tr], y[tr])
        if hasattr(pipe.named_steps["model"], "predict_proba"):
            oof_proba[te] = pipe.predict_proba(X.iloc[te])[:, 1]
        else:
            # fallback
            oof_proba[te] = pipe.decision_function(X.iloc[te])
        oof_pred[te] = (oof_proba[te] >= 0.5).astype(int)

    auc = roc_auc_score(y, oof_proba)
    acc = accuracy_score(y, oof_pred)
    p, r, f1, _ = precision_recall_fscore_support(y, oof_pred, average="binary", zero_division=0)
    return {"auc": auc, "accuracy": acc, "precision": p, "recall": r, "f1": f1}


# -----------------------------
# Permutation importance (single holdout, group-aware)
# -----------------------------
def permutation_importance_holdout(
    df: pd.DataFrame,
    feature_cols: List[str],
    task: str = "regression",
    model_name: str = "ridge",
    test_size: float = 0.2,
    random_state: int = 0,
    n_repeats: int = 10
) -> pd.DataFrame:
    X = df[feature_cols]
    groups = df["event_id"].values

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    tr, te = next(gss.split(X, groups=groups))

    if task == "regression":
        y = df["recovery_rate"].values
        if model_name == "ridge":
            model = Ridge(alpha=1.0, random_state=0)
            pre = make_preprocessor(feature_cols, scale=True)
        else:
            model = GradientBoostingRegressor(random_state=0)
            pre = make_preprocessor(feature_cols, scale=False)
        scoring = "neg_mean_absolute_error"
    elif task == "classification":
        y = df["poor_recovery"].values
        if model_name == "logreg":
            model = LogisticRegression(max_iter=500, class_weight="balanced")
            pre = make_preprocessor(feature_cols, scale=True)
        else:
            model = GradientBoostingClassifier(random_state=0)
            pre = make_preprocessor(feature_cols, scale=False)
        scoring = "roc_auc"
    else:
        raise ValueError("task must be 'regression' or 'classification'")

    pipe = Pipeline([("pre", pre), ("model", model)])
    pipe.fit(X.iloc[tr], y[tr])

    perm = permutation_importance(
        pipe, X.iloc[te], y[te],
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state
    )

    out = pd.DataFrame({
        "feature": feature_cols,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std
    }).sort_values("importance_mean", ascending=False)

    return out


# -----------------------------
# Main (example run)
# -----------------------------
def main(data_dir: str):
    paths = Paths(data_dir=Path(data_dir))
    tables = load_rhr_tables(paths)

    df = build_recovery_dataset(tables["stop_to_start"], tables["summaries"], poor_q=0.20)

    X, feature_cols = select_features(df)

    # Drop columns that are entirely missing (common in this dataset)
    non_all_nan = [c for c in feature_cols if not df[c].isna().all()]
    feature_cols = non_all_nan

    # Regression CV
    reg_ridge = group_cv_regression(df, feature_cols, model_name="ridge")
    reg_gbr = group_cv_regression(df, feature_cols, model_name="gbr")

    # Classification CV
    clf_lr = group_cv_classification(df, feature_cols, model_name="logreg")
    clf_gbc = group_cv_classification(df, feature_cols, model_name="gbc")

    print("Rows:", len(df), "Features:", len(feature_cols))
    print("\nRegression (predict recovery_rate):")
    print("  Ridge:", reg_ridge)
    print("  GBR  :", reg_gbr)

    print("\nClassification (poor_recovery bottom 20%):")
    print("  LogReg:", clf_lr)
    print("  GBC   :", clf_gbc)

    # Permutation importance (holdout)
    imp_reg = permutation_importance_holdout(df, feature_cols, task="regression", model_name="gbr")
    print("\nTop regression drivers (perm importance):")
    print(imp_reg.head(15))

    imp_clf = permutation_importance_holdout(df, feature_cols, task="classification", model_name="gbc")
    print("\nTop classification drivers (perm importance):")
    print(imp_clf.head(15))


# if __name__ == "__main__":
#     # Set this to the folder containing your CSVs (e.g., final/data/raw)
#     main(data_dir="final/data/raw")
