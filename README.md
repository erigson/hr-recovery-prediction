# Running Heart Rate Recovery Prediction

**Cornell Tech — Applied Machine Learning (CS 5785) | Spring 2026**

Predicting post-run cardiovascular recovery from wearable sensor data using gradient boosting with group-aware cross-validation.

---

## Overview

Heart rate recovery (HRR) is a key indicator of cardiovascular fitness — how fast your heart rate drops after exercise predicts long-term health outcomes. This project builds two models on real Garmin running data:

- **Regression**: Predict the continuous `recovery_rate` (HR drop per second after stopping)
- **Classification**: Flag "poor recovery" events (bottom 20th percentile)

Both models use **GroupKFold CV** — holding out entire runs at a time — to prevent data leakage across recovery events from the same athlete.

---

## Results

| Task | Metric | Score |
|---|---|---|
| Regression | R² | 0.515 |
| Regression | MAE | 0.253 |
| Regression | RMSE | 0.736 |
| Classification | AUC | **0.967** |
| Classification | Accuracy | 0.931 |
| Classification | Precision | 0.889 |
| Classification | F1 | 0.813 |

**Top predictive features**: `rest_time`, `heart_rate_start`, `heart_rate_stop` — suggesting that pre-recovery HR state and rest duration dominate recovery dynamics.

---

## Dataset

[Running Heart Rate Recovery](https://www.kaggle.com/datasets/mcandocia/running-heart-rate-recovery) — Garmin GPS/HR data across hundreds of outdoor runs from a single athlete. Loaded via `kagglehub`.

Key tables: `s1_stop_to_start` (recovery intervals), `s1_summaries` (run-level aggregates), `ph_scores` (fitness scores).

---

## Repository Structure

```
├── notebooks/
│   ├── pilot_recovery_validation.ipynb   # Main modeling notebook (regression + classification)
│   └── recovery_nontebook_2.ipynb        # Exploratory analysis
├── src/
│   ├── rhr_features_and_models.py        # Recovery pipeline: feature engineering, Group CV, permutation importance
│   └── rhr_pilot.py                      # Pilot scripts
├── fig_expected_vs_actual.png            # Regression: predicted vs actual recovery rate
├── fig_perm_importance_top10.png         # Top 10 permutation importances
├── fig_residual_hist.png                 # Residual distribution
└── requirements.txt
```

---

## Setup

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Then open `notebooks/pilot_recovery_validation.ipynb`. The dataset downloads automatically via `kagglehub` on first run (requires a Kaggle account).

---

## Methods

- **Feature engineering**: Rolling heart rate windows, speed/distance context, temperature, cumulative fatigue metrics
- **Leakage prevention**: `GroupKFold` splits by `event_id` so no recovery events from the same run appear in both train and test
- **Models**: `GradientBoostingRegressor` / `GradientBoostingClassifier` (sklearn)
- **Explainability**: Permutation importance on a held-out run split
