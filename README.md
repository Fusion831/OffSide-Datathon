# ⚽ OffSide 2026 — Football Player Goal Prediction

> **IEEE Computer Society MUJ · Football Analytics Competition**  
> Binary classification on 1.88M+ player-match observations across 12 seasons of European football.

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![CatBoost](https://img.shields.io/badge/CatBoost-GPU-orange?logo=yandex)](https://catboost.ai)
[![LightGBM](https://img.shields.io/badge/LightGBM-GBDT-green)](https://lightgbm.readthedocs.io)
[![Validation AP](https://img.shields.io/badge/Validation%20AP-0.696-brightgreen)](#key-results)

---

## Problem Statement

**Can we infer whether a player scored in a given football match, given rich match-context and historical player data?**

The target variable is `scored_flag` — a binary label indicating whether a player scored at least one goal in a match. This is a severely **imbalanced classification problem** (positive rate: **8.5%**) evaluated on **Average Precision (AP)**, a ranking-based metric suited for imbalanced settings.

The key insight from EDA: the competition provides *post-match context features* (minutes played, scorelines, etc.) in both train and test, making this a **match-inference** task rather than a pre-kickoff prediction. This fundamentally shapes valid feature engineering and leakage policy.

---

## Dataset

| Property | Value |
|---|---|
| **Train rows** | 1,319,813 |
| **Test rows** | 565,635 |
| **Features (raw)** | 67 |
| **Engineered features (final)** | 90+ |
| **Unique players** | 47,000+ |
| **Unique clubs** | 299 |
| **Competitions** | 67 |
| **Seasons** | 2012 – 2025 |
| **Target positive rate** | 8.54% |
| **Evaluation metric** | Average Precision (AP) |

**Data sources combined:** player profiles, match participation records, Transfermarkt market valuations, international appearance data, Understat xG analytics, and engineered football-intelligence features.

**Train/Test overlap:** 96.6% of test players appear in the training set, and 97.0% of test clubs appear in training — making historical player and team aggregates highly feasible.

---

## Methodology

### 1 · Exploratory Data Analysis (`src/01_eda.py`, `src/02_identity_analysis.py`)

- Audited train/test schema parity and confirmed no duplicate rows or IDs.
- Reverse-engineered `appearance_id` structure (format: `player_id_game_id`) through frequency analysis.
- Performed univariate AP scoring on every feature to rank signal strength.
- Computed a full **leakage audit** against feature catalog metadata (HIGH/MEDIUM/LOW risk classification).
- Analysed target rates across position, sub-position, competition type, market value tier, minutes played bucket, and season — revealing significant stratification.
- Computed train-test distribution shift across all numeric features.
- Confirmed **historical feature feasibility**: 96.6% player overlap and median 22 appearances per player.

Key finding: `avg_xG` (AP=0.229), `avg_npxG` (AP=0.227), and `avg_shots` (AP=0.211) are the dominant univariate signals — aligned with football domain understanding.

### 2 · Feature Engineering

Two-phase chronological feature engineering pipeline, designed to be **leak-proof by construction**:

**Phase 1 — Career & Season Aggregates** (`src/05_aggregate_features.py`, `src/10_final_prediction_blend.py`)

All aggregates computed via **Out-of-Fold (OOF) groupby** for train and from full-train for test. No future data bleeds into any validation fold.

| Feature Group | Features |
|---|---|
| Career history | `player_appearance_count`, `player_scoring_rate`, `player_avg_xG_hist`, `player_avg_npxG_hist`, `player_avg_shots_hist`, `player_avg_minutes_hist` |
| Season-level | `player_season_scoring_rate`, `player_season_avg_xG`, `player_season_avg_npxG`, `player_season_avg_shots`, `player_season_appearance_count` |
| Club-level | `home_club_scoring_rate`, `away_club_scoring_rate`, `home/away_club_avg_goals_scored` |
| Competition | `competition_scoring_rate`, `country_scoring_rate` |

**Phase 2 — Form, Opponent Strength & Relative Position** (`src/06_phase2_aggregates.py`, `src/10_final_prediction_blend.py`)

Chronological rolling windows with leakage-safe `.shift(1)` guards before all cumulative operations:

| Feature Group | Features |
|---|---|
| Recent form (L5/L10) | `player_last5_scoring_rate`, `player_last10_scoring_rate`, `player_last5/10_avg_xG/npxG/shots` |
| xG trend | `player_xG_trend_last5`, `player_xG_trend_last10` (ratio of recent vs career) |
| Opponent strength | `opponent_conceding_rate`, `opponent_avg_goals_allowed`, `opponent_goal_environment` |
| Position-relative | `player_vs_position_scoring_rate`, `player_vs_position_xG_rate`, `player_vs_position_shot_rate` |

### 3 · Model Selection & Cross-Validation

Gradient boosted tree models were selected based on their strong performance with tabular data, native handling of categoricals (CatBoost), and efficient GPU training.

**Validation strategy:** Stratified 5-fold cross-validation on the full 1.3M-row training set.

**Models:**
- **CatBoost** — GPU-accelerated, native categorical encoding, tuned via grid search.
  - Best hyperparameters: `depth=8`, `lr=0.1`, `l2_leaf_reg=5.0`, `bagging_temp=1.0` at 797 iterations.
- **LightGBM** — `num_leaves=31`, `lr=0.05`, early stopping.
- **Ensemble blend** — OOF-optimised weighted average of CatBoost and LightGBM predictions.

### 4 · Leakage Prevention & Integrity Audits

A 4-tier audit system was implemented in the final prediction scripts:

| Tier | Check |
|---|---|
| **Tier 1** | Feature construction: shape validation, required feature existence, missingness health |
| **Tier 2** | Forward-leakage validation: chronological player history verified row-by-row |
| **Tier 3** | Model audit: fold-level AP variance, phase comparison, sanity thresholds |
| **Tier 4** | Submission sanity: distribution comparison, prediction statistics, NaN/Inf checks |
| **Tier 0** | Submission integrity: exact alignment with sample_submission.csv template |

---

## Key Results

### Model Performance (5-Fold Stratified CV)

| Model | Stage | Metric | Score |
|---|---|---|---|
| **CatBoost** (tuned) | Validation AP | 5-fold mean | **0.696** |
| CatBoost (baseline) | Validation PRAUC | 1-fold | 0.475 |
| LightGBM (baseline) | Validation AP | 5-fold mean | 0.413 ± 0.002 |
| LightGBM (baseline) | Validation AP | 3-fold mean | 0.410 ± 0.002 |
| Naive baseline | AP (majority class rate) | — | 0.085 |

### Feature Signal Ranking (Univariate AP)

| Rank | Feature | Univariate AP | Type |
|---|---|---|---|
| 1 | `avg_xG` | 0.229 | xG Analytics |
| 2 | `avg_npxG` | 0.227 | xG Analytics |
| 3 | `avg_shots` | 0.211 | xG Analytics |
| 4 | `avg_xGChain` | 0.173 | xG Analytics |
| 5 | `goal_per_cap` | 0.167 | International |
| 6 | `avg_xA` | 0.161 | xG Analytics |
| 7 | `avg_key_passes` | 0.144 | xG Analytics |
| 8 | `is_attacker` | 0.135 | Position Flag |
| 9 | `highest_market_value_in_eur` | 0.128 | Market Value |

### Target Distribution by Position

| Position | Scoring Rate | Count |
|---|---|---|
| Attack | **17.3%** | 372,175 |
| Midfield | 7.7% | 409,269 |
| Defender | 3.7% | 444,671 |
| Goalkeeper | **0.02%** | 92,638 |

### Best Hyperparameters (CatBoost Grid Search)

```python
{
    'depth': 8,
    'learning_rate': 0.1,
    'l2_leaf_reg': 5.0,
    'bagging_temperature': 1.0,
    'iterations': 797
}
# Validation AP: 0.69607
```

---

## Visualizations

### 1. Feature Importance Plot
Horizontal bar chart showing the relative gain (importance) of the top features used in the baseline model. Advanced football metrics like `sub_position` and expected goals (`avg_xG`) are among the most critical signals.

![LightGBM Feature Importance](images/feature_importance.png)

### 2. Target Rate by Position
Scoring probability distribution across different roles, illustrating the highly imbalanced nature of the dataset and the strong predictive power of position groupings.

![Target Scoring Rate by Position](images/target_rate_by_position.png)

### 3. Missingness & Target Rate Correlation
Analysis of missing data across top features. The line chart indicates that when these advanced metrics are missing, the target scoring rate deviates significantly from the 8.54% global baseline, showing that missingness itself carries informative signal.

![Missingness Analysis](images/missingness_analysis.png)

---

## Repository Structure

```
OffSide-Datathon/
│
├── src/                          # All pipeline scripts, numbered by execution order
│   ├── 01_eda.py                 # Exploratory data analysis → artifacts/
│   ├── 02_identity_analysis.py  # Identifier reverse engineering, overlap analysis
│   ├── 03_baseline_models.py    # LightGBM baseline (5-fold & 3-fold CV)
│   ├── 04_catboost_cv.py        # CatBoost baseline 5-fold CV
│   ├── 05_aggregate_features.py # Phase 1: OOF player/club/competition aggregates
│   ├── 06_phase2_aggregates.py  # Phase 2: form, trend, opponent, relative features
│   ├── 07_full_train_predict.py # Full-train CatBoost prediction (v1)
│   ├── 08_full_train_predict_corrected.py  # Corrected version with bug fixes
│   ├── 09_raw_baseline_predict.py          # Sanity-check raw baseline submission
│   ├── 10_final_prediction_blend.py        # CatBoost + LightGBM blend (final)
│   ├── 11_final_prediction_catboost.py     # CatBoost-only final submission
│   ├── 12_final_push.py         # Pre-submission final alignment check
│   └── 13_final_prediction_fast.py         # Faster variant for iteration speed
│
├── notebooks/
│   └── FINAL_SUBMISSION.ipynb   # Final competition submission notebook
│
├── reports/                     # Auto-generated analysis reports (markdown)
│   ├── eda_report.md            # EDA findings and competition intelligence
│   ├── baseline_modeling_report.md
│   ├── catboost_baseline_report.md
│   └── lightgbm_baseline_report.md
│
├── artifacts/                   # Computed artifacts (CSVs gitignored by default)
│   ├── feature_rankings.csv     # Univariate AP ranking of all 67 features
│   ├── leakage_audit.csv        # Leakage risk audit per feature
│   ├── baseline_feature_importance.csv  # LightGBM + CatBoost feature importance
│   ├── target_analysis.csv      # Target rate breakdowns by all categorical groups
│   ├── missingness_report.csv   # Missing value + target-rate-by-missingness report
│   ├── train_test_shift.csv     # Distribution shift analysis across all features
│   ├── CompetitionIdentifiers/  # Player/team/competition overlap analysis
│   └── aggregates/              # Phase 1 aggregate snapshots
│
├── data/                        # Competition data (gitignored — not redistributable)
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
│
├── docs/
│   └── project_context.md       # Full competition context, philosophy, and strategy
│
├── data_dictionary.csv          # Feature descriptions
├── feature_catalog.csv          # Feature groups, types, leakage risk assessments
├── .gitignore
└── README.md
```

---

## Technical Skills Demonstrated

| Domain | Skills |
|---|---|
| **Data Engineering** | Large-scale tabular data processing (1.88M rows), chronological sorting, OOF aggregation, `merge_asof` for time-aware joins |
| **EDA** | Univariate AP scoring, leakage auditing, missingness-as-signal analysis, train/test distribution shift, target stratification |
| **Feature Engineering** | Rolling windows, lagged shifts, cumulative statistics, position-relative features, opponent-adjusted scoring environment |
| **ML — Gradient Boosting** | CatBoost (GPU, categorical encoding, early stopping), LightGBM (DART/GBDT), hyperparameter tuning via grid search |
| **Model Evaluation** | Average Precision, PR-AUC, stratified k-fold, OOF stacking, blend weight optimisation |
| **Data Integrity** | 4-tier automated audit system (construction → leakage → model → submission) |
| **Python Stack** | `pandas`, `numpy`, `scikit-learn`, `catboost`, `lightgbm`, `os`, `time` |

---

## Lessons Learned

1. **Leakage is architectural, not an afterthought.** The competition's post-match features (`minutes_played`, scorelines) are available in both train and test — the problem is inference, not pre-kickoff prediction. Getting this framing right was critical.

2. **Chronological OOF is essential.** Simple grouped averages computed from the full training set introduce target leakage. Using `.shift(1)` before cumulative operations and OOF-only aggregation for validation folds was the correct approach.

3. **xG metrics dominate.** Expected goals metrics (`avg_xG`, `avg_npxG`, `avg_shots`) are the strongest signals, confirming football analytics literature. Market value is informative but secondary.

4. **CatBoost > LightGBM on raw features.** CatBoost's native categorical handling gives a significant advantage on this dataset (PRAUC 0.475 vs AP 0.413 at baseline). The gap narrows with engineered features.

5. **Position stratification matters.** Goalkeepers score in 0.02% of appearances vs forwards at 17.3%. Any valid model must learn this hierarchy.

6. **96.6% player overlap** means historical player features generalise well to the test set. This justified investing heavily in player-level temporal engineering.

---

## Future Improvements

- [ ] **Hyperparameter search for LightGBM** — only CatBoost was grid-searched; LightGBM used defaults.
- [ ] **Stacking** — train a meta-learner on CatBoost + LightGBM OOF predictions instead of a linear blend.
- [ ] **XGBoost** — add a third estimator for the ensemble to improve prediction diversity.
- [ ] **Player embedding** — represent each player as a learned embedding rather than statistical aggregates.
- [ ] **Probability calibration** — isotonic regression or Platt scaling to improve calibrated probabilities for AP metric.
- [ ] **Temporal cross-validation** — use season-based splits instead of random stratified folds to better simulate real-world deployment.
- [ ] **Optuna** — replace manual grid search with Bayesian optimisation for hyperparameter tuning.

---

## Running the Pipeline

```bash
# Clone and install dependencies
git clone https://github.com/<your-username>/OffSide-Datathon.git
cd OffSide-Datathon
pip install catboost lightgbm scikit-learn pandas numpy

# Place competition data in data/ (not redistributable)
# data/train.csv, data/test.csv, data/sample_submission.csv

# Run in order:
python src/01_eda.py                          # EDA + artifacts
python src/02_identity_analysis.py            # Identifier analysis
python src/03_baseline_models.py              # LightGBM baseline
python src/04_catboost_cv.py                  # CatBoost baseline CV
python src/05_aggregate_features.py           # Phase 1 feature engineering
python src/06_phase2_aggregates.py            # Phase 2 feature engineering
python src/11_final_prediction_catboost.py    # Final submission (CatBoost)
# or
python src/10_final_prediction_blend.py       # Final submission (CB+LGB blend)
```

> ⚠️ GPU required for CatBoost training scripts (`task_type='GPU'`). To run on CPU, change to `task_type='CPU'` in the relevant scripts.

---

## Competition Context

**Competition:** IEEE Computer Society MUJ — OffSide 2026 Football Analytics Challenge  
**Task:** Binary classification — predict `scored_flag` (did the player score in this match?)  
**Metric:** Average Precision (area under the Precision-Recall curve)  
**Dataset:** Player-match appearance records from 67 European football competitions, seasons 2012–2025

---

*Built with rigorous engineering discipline: every feature is leak-proof, every model is validated with cross-validation, and every submission passes a multi-tier integrity audit.*
