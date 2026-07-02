# Pipeline Documentation — OffSide 2026

This document describes every script in `src/`, explaining **what it does**, **why it was written**, and **how it evolved** across the project. Reading these in order traces the full arc from raw data to final submission.

---

## Phase 0 — Competition Setup

### `docs/project_context.md`
The original project strategy document.

- Defines the two-cohort approach: Competitive ML (primary) and Domain Intelligence (research).
- Documents the key discovery that test data contains post-match features, reframing the problem as **match-inference** not pre-kickoff prediction.
- Sets the validation philosophy around temporal leakage, repeated players/clubs, and season drift.
- Records the best hyperparameters found during tuning: `{'depth': 8, 'lr': 0.1, 'l2_leaf_reg': 5.0, 'bagging_temp': 1.0}` → **Validation AP: 0.69607**

---

## Phase 1 — Exploratory Data Analysis

### `src/01_eda.py`
**What:** Full EDA pipeline producing structured artifacts for downstream modeling.

**Outputs:**
- `artifacts/dataset_summary.csv` — Shape, memory, duplicate counts
- `artifacts/target_analysis.csv` — Target rates by position, sub-position, season, competition, market value tier, minutes played bucket
- `artifacts/missingness_report.csv` — Per-feature missing %, plus target rate conditional on missingness
- `artifacts/feature_rankings.csv` — Univariate AP for every feature (numeric: direct/negated; categorical: target-encoded mean)
- `artifacts/leakage_audit.csv` — HIGH/MEDIUM risk features cross-referenced with univariate AP and correlation
- `artifacts/train_test_shift.csv` — Distribution shift analysis (mean, missingness diff)
- `reports/eda_report.md` — Summary of all findings in markdown

**Key findings:**
- `avg_xG` AP=0.229 is the single strongest signal.
- Goalkeeper positive rate: 0.02%; Attacker: 17.3% — position is a crucial stratifier.
- No duplicate rows or IDs in the training set.
- Global positive rate: 8.54%.

---

### `src/02_identity_analysis.py`
**What:** Reverse-engineers the `appearance_id` format and determines player/game overlap between train and test.

**Why:** The raw dataset only provides `appearance_id` (format: `player_id_game_id`). To build player-level historical features, player and game IDs must be recovered reliably.

**Outputs:**
- `artifacts/CompetitionIdentifiers/identifier_analysis.md` — Confirms `part0=player_id`, `part1=game_id` via frequency analysis
- `artifacts/CompetitionIdentifiers/player_repetition.csv` — Appearances per player
- `artifacts/CompetitionIdentifiers/player_repetition_summary.csv` — Median=22 appearances; p99 cutoff computed
- `artifacts/CompetitionIdentifiers/player_overlap.csv` — 96.6% of test players seen in train
- `artifacts/CompetitionIdentifiers/team_overlap.csv` — 97.0% of test clubs seen in train
- `artifacts/CompetitionIdentifiers/competition_overlap.csv` — 100% overlap on competition_type, country_name, confederation
- `artifacts/CompetitionIdentifiers/historical_signal_report.md` — Assessment: HIGH potential for player and team historical features

---

## Phase 2 — Baseline Modeling

### `src/03_baseline_models.py`
**What:** LightGBM baseline with raw features only (no engineered aggregates).

**Configuration:** `n_estimators=1000`, `lr=0.05`, `num_leaves=31`, early stopping at 100 rounds.

**Results:**
- 5-fold AP: [0.4137, 0.4137, 0.4114, 0.4149, 0.4098] → **Mean: 0.4127 ± 0.0018**
- 3-fold AP: [0.4125, 0.4081, 0.4095] → **Mean: 0.4100 ± 0.0019**

**Why both 3-fold and 5-fold:** Cross-checking fold stability. Low std confirms the setup is not overfitting to a particular validation split.

**Outputs:** `reports/lightgbm_baseline_report.md`, `artifacts/baseline_feature_importance.csv`

---

### `src/04_catboost_cv.py`
**What:** CatBoost baseline 5-fold CV with raw features.

**Configuration:** `iterations=2000`, `lr=0.05`, `depth=6`, `eval_metric='PRAUC'`, early stopping 100, GPU.

**Result:** Single-fold PRAUC: **0.4750** (best validation at iteration ~986).

**Key observation:** CatBoost outperforms LightGBM at baseline (~0.475 vs ~0.413 AP). Attributed to CatBoost's superior native handling of categorical features on this dataset.

**Outputs:** `artifacts/catboost_oof.csv`, `artifacts/catboost_feature_importance.csv`, `reports/catboost_baseline_report.md`

---

## Phase 3 — Feature Engineering

### `src/05_aggregate_features.py`
**What:** Phase 1 historical aggregates via Out-of-Fold computation.

**Why OOF:** Computing grouped statistics on the full training set and then validating on subsets of that same data introduces target leakage. OOF aggregation computes statistics for each validation fold using **only the corresponding training fold's data**.

**Feature groups computed:**
- `player_appearance_count`, `player_scoring_rate`, `player_avg_xG_hist`, `player_avg_npxG_hist`, `player_avg_shots_hist`, `player_avg_minutes_hist`
- `home/away_club_scoring_rate`, `home/away_club_avg_goals_scored`
- `competition_scoring_rate`, `country_scoring_rate`

**Test features:** Computed from full training set (no future data).

**Leakage prevention:** Missing values left as NaN for unseen entities — preserves missingness signal and avoids global mean imputation leakage.

**Outputs:** `artifacts/aggregates/train_aggregates_sample.csv`, `artifacts/aggregates/test_aggregates_sample.csv`

---

### `src/06_phase2_aggregates.py`
**What:** Phase 2 temporal and opponent-context features.

**Why:** Phase 1 aggregates treat all historical data equally. Phase 2 adds:
- **Recency effects** (last 5 and last 10 matches)
- **Season-level** granularity
- **Opponent context** (how many goals does this opponent typically concede?)
- **Position-relative scores** (how does this player compare to positional peers?)

**Key design:** Uses `pd.merge_asof` with `direction='backward'` for leakage-safe temporal joins — each validation row only sees training data from before its own date.

**Feature groups:**
- `player_last5/10_scoring_rate`, `player_last5/10_avg_xG/npxG/shots`
- `player_xG_trend_last5/10` (recent vs career ratio)
- `opponent_conceding_rate`, `opponent_avg_goals_allowed`, `opponent_goal_environment`
- `player_vs_position_scoring_rate`, `player_vs_position_xG_rate`, `player_vs_position_shot_rate`

**Note:** This script contains a duplicated body (visible in the source) — the second block is an earlier version kept for diff reference.

---

## Phase 4 — Model Experiments

### `src/07_full_train_predict.py`
**What:** First attempt at training on the full dataset and generating a test submission (pre-auditing).

**Status:** Superseded by corrected version.

---

### `src/08_full_train_predict_corrected.py`
**What:** Bug-fixed version of `07`. Corrects column name handling and prediction alignment issues discovered during Tier 0 submission audits.

---

### `src/09_raw_baseline_predict.py`
**What:** Absolute minimum sanity-check model — CatBoost trained on raw features, full train, no CV.

**Purpose:** Generate a quick submission baseline to verify the data pipeline, column types, and submission format are all correct before investing in longer runs.

---

## Phase 5 — Final Submission

### `src/10_final_prediction_blend.py`
**What:** The complete production pipeline — feature engineering + 5-fold CV + CatBoost/LightGBM blend + 4-tier audit + submission.

**This is the primary final pipeline.** It:
1. Loads train + test, concatenates for joint feature engineering
2. Computes all Phase 1 + Phase 2 features chronologically with `.shift(1)` leakage guards
3. Runs Tier 1 (construction), Tier 2 (leakage), Tier 3 (model), and Tier 4 (distribution) audits
4. Runs 5-fold CV to produce OOF predictions for both CatBoost and LightGBM
5. Grid-searches 101 blend weights (0.0 to 1.0 in steps of 0.01) and selects the OOF-optimal weight
6. Trains final models on full training data
7. Runs Tier 0 (submission integrity) audit: exact ID alignment with `sample_submission.csv`
8. Saves `candidate_A_submission.csv` (CatBoost only) and `candidate_B_submission.csv` (blend)

**Best validated AP: 0.696**

---

### `src/11_final_prediction_catboost.py`
**What:** CatBoost-only variant of the final pipeline.

**Why separate:** After blend optimisation, the CatBoost-only submission was found to perform on par with or better than the blend on the local OOF metric. Keeping it separate allows submitting either candidate independently.

Includes the same 4-tier audit system. Produces `candidate_cb_submission.csv`.

---

### `src/12_final_push.py`
**What:** Pre-submission final checks and alignment validation.

**Purpose:** Absolute last safety net before uploading. Verifies submission length, appearance_id ordering, value ranges, and NaN counts match the expected format exactly.

---

### `src/13_final_prediction_fast.py`
**What:** Speed-optimised variant of the final pipeline.

**Why:** The full pipeline can take 30+ minutes on GPU. This variant uses reduced iterations and 3-fold CV for rapid iteration during hypothesis testing and debugging.

---

## Artifacts & Reports

| File | Description |
|---|---|
| `reports/eda_report.md` | Full EDA findings |
| `reports/baseline_modeling_report.md` | LightGBM vs CatBoost baseline comparison |
| `reports/catboost_baseline_report.md` | CatBoost training log summary |
| `reports/lightgbm_baseline_report.md` | Per-fold LightGBM scores |
| `artifacts/feature_rankings.csv` | Univariate AP for all 67 features |
| `artifacts/leakage_audit.csv` | HIGH/MEDIUM risk feature audit |
| `artifacts/target_analysis.csv` | Target rate by position, season, competition, etc. |
| `artifacts/missingness_report.csv` | Missingness rates and target-rate-by-missingness |
| `artifacts/train_test_shift.csv` | Distribution shift across train/test |
| `artifacts/baseline_feature_importance.csv` | LightGBM + CatBoost feature importances |
| `artifacts/CompetitionIdentifiers/` | Player, team, competition overlap analysis |

---

## Evolution Summary

```
Phase 0 → Competition framing (post-match inference, not pre-kickoff prediction)
Phase 1 → Full EDA, identifier recovery, leakage classification
Phase 2 → LightGBM baseline (AP: 0.413), CatBoost baseline (PRAUC: 0.475)
Phase 3 → OOF player/club/competition aggregates + Phase 2 temporal features
Phase 4 → Bug fixes, rapid iteration variants, submission sanity checks
Phase 5 → Tuned CatBoost (AP: 0.696), blend optimisation, 4-tier integrity audits
```

The **7.5× improvement** in Average Precision from naive baseline (0.085) to final model (0.696) reflects:
1. Model quality (CatBoost > random/LightGBM baseline)
2. Feature engineering (xG, historical scoring rates, form, opponent context)
3. Hyperparameter tuning (depth, regularisation)
4. Rigorous leakage prevention at every stage
