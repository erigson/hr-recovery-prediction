# rhr_performance_lib.py
from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance


# -----------------------------
# 1) Build performance dataset (lap-level)
# -----------------------------
def build_performance_dataset_from_laps(
    laps: pd.DataFrame,
    min_time_elapsed: float = 120.0,
    drop_speed_past: bool = True,
) -> pd.DataFrame:
    """
    Unit: one row per lap timestamp (within-run segment).
    Target: speed (current).
    """
    df = laps.copy()

    # Timestamps
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    # Basic cleaning
    df = df[df["speed"].notna()].copy()
    df = df[df["speed"] > 0].copy()

    # Remove very early points (often noisy / warmup artifacts)
    if "time_elapsed" in df.columns:
        df = df[df["time_elapsed"].fillna(0) >= min_time_elapsed].copy()

    # Optional: remove speed_past_* to avoid making the model trivial
    if drop_speed_past:
        speed_past_cols = [c for c in df.columns if c.startswith("speed_past_")]
        df = df.drop(columns=speed_past_cols, errors="ignore")

    return df


# -----------------------------
# 2) Feature selection (leakage-safe for speed)
# -----------------------------
def select_speed_features(df: pd.DataFrame) -> list[str]:
    """
    Predict current speed without using speed history directly (optional) and without using target column itself.
    Uses HR/fatigue/terrain/temp windows and context.
    """
    feature_cols = []

    # Core instantaneous/context fields (safe)
    for c in ["heart_rate", "cadence", "altitude", "distance", "time_elapsed", "total_running_time", "rest_time", "n_rests"]:
        if c in df.columns:
            feature_cols.append(c)

    # Temperature fields (varies by availability)
    for c in ["avg_temperature", "max_temperature", "avg_temp", "avg_temp_mean", "avg_temp_mode"]:
        if c in df.columns:
            feature_cols.append(c)

    # Past-window HR / terrain / fatigue (good “context” features)
    prefixes = ["heart_rate_past_", "altitude_change_past_", "total_time_spent_running_past_"]
    feature_cols += [c for c in df.columns if any(c.startswith(p) for p in prefixes)]

    # Drop obvious non-features
    drop = {"event_id", "lap_id", "timestamp", "timezone", "timestamp_utc", "timestamp_previous", "start_time", "event", "event_type", "speed"}
    feature_cols = [c for c in feature_cols if c not in drop]

    # Deduplicate while preserving order
    seen = set()
    out = []
    for c in feature_cols:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _make_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([("num", num_pipe, feature_cols)], remainder="drop")


# -----------------------------
# 3) Group-aware CV for expected speed
# -----------------------------
def group_cv_expected_speed(
    df: pd.DataFrame,
    feature_cols: list[str],
    n_splits: int = 5
) -> dict:
    X = df[feature_cols]
    y = df["speed"].values
    groups = df["event_id"].values

    model = GradientBoostingRegressor(random_state=0)
    pipe = Pipeline([("pre", _make_preprocessor(feature_cols)), ("model", model)])

    oof = np.full(len(df), np.nan)
    gkf = GroupKFold(n_splits=n_splits)

    for tr, te in gkf.split(X, y, groups):
        pipe.fit(X.iloc[tr], y[tr])
        oof[te] = pipe.predict(X.iloc[te])

    mae = mean_absolute_error(y, oof)
    rmse = float(np.sqrt(mean_squared_error(y, oof)))  # compatible across sklearn versions
    r2 = r2_score(y, oof)

    return {"mae": mae, "rmse": rmse, "r2": r2, "oof_pred": oof}


# -----------------------------
# 4) Underperformance definition + run summaries
# -----------------------------
def flag_underperformance(residuals: np.ndarray, method: str = "z", z: float = 2.0, quantile: float = 0.10) -> np.ndarray:
    """
    residual = actual_speed - expected_speed
    Underperformance = large negative residual
    """
    r = residuals.copy()
    if method == "z":
        thr = np.nanmean(r) - z * np.nanstd(r)
        return (r < thr).astype(int)
    if method == "quantile":
        thr = np.nanquantile(r, quantile)
        return (r <= thr).astype(int)
    raise ValueError("method must be 'z' or 'quantile'")


def summarize_underperformance_by_run(df: pd.DataFrame, residual_col: str = "residual", flag_col: str = "underperform_flag") -> pd.DataFrame:
    g = df.groupby("event_id", as_index=False).agg(
        n_points=("event_id", "size"),
        mean_residual=(residual_col, "mean"),
        p10_residual=(residual_col, lambda x: np.nanquantile(x, 0.10)),
        underperform_rate=(flag_col, "mean"),
    )
    return g.sort_values("underperform_rate", ascending=False)


# -----------------------------
# 5) Explanation: permutation importance (holdout split by run)
# -----------------------------
def permutation_importance_speed(
    df: pd.DataFrame,
    feature_cols: list[str],
    test_size: float = 0.2,
    random_state: int = 0,
    n_repeats: int = 10
) -> pd.DataFrame:
    X = df[feature_cols]
    y = df["speed"].values
    groups = df["event_id"].values

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    tr, te = next(gss.split(X, y, groups))

    pipe = Pipeline([
        ("pre", _make_preprocessor(feature_cols)),
        ("model", GradientBoostingRegressor(random_state=0))
    ])
    pipe.fit(X.iloc[tr], y[tr])

    perm = permutation_importance(
        pipe, X.iloc[te], y[te],
        scoring="neg_mean_absolute_error",
        n_repeats=n_repeats,
        random_state=random_state
    )

    out = pd.DataFrame({
        "feature": feature_cols,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std
    }).sort_values("importance_mean", ascending=False)

    return out
