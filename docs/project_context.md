# OffSide 2026 - Project Context

## Competition Overview

This repository is dedicated to the IEEE Computer Society MUJ OffSide 2026 Football Analytics Challenge.

### Objective

Predict whether a player scores at least one goal during a football match.

Target:

```python
scored_flag
```

Binary classification:

* 0 = Player did not score
* 1 = Player scored at least one goal

Participants must submit a probability prediction for each row in the test dataset.

Evaluation Metric:

```text
Average Precision (AP)
```

This is a ranking-based metric designed for imbalanced binary classification.

---

## Competition Philosophy

The goal is not simply to produce a valid model.

The goal is leaderboard victory.

The project is organized into two major cohorts:

### Cohort 1: Competitive Machine Learning

Focus on proven competition techniques:

* Extensive EDA
* Leakage analysis
* Feature engineering
* Target encoding
* Aggregations
* Cross-validation design
* CatBoost
* LightGBM
* XGBoost
* Blending
* Stacking
* Probability calibration
* Ensembling

This is the primary path.

---

### Cohort 2: Domain Intelligence & Research

Focus on discovering information not obvious from the dataset alone.

Sources may include:

* Football analytics research
* Sports analytics literature
* Domain-specific scoring patterns
* Tactical football insights
* Competition-specific behavior
* External reasoning about player roles and scoring tendencies

This cohort exists to generate unconventional ideas after the standard competition pipeline is established.

---

## Available Files

### Core Data

```text
data/train.csv
data/test.csv
data/sample_submission.csv
```

### Metadata

```text
data/data_dictionary.csv
```

Contains descriptions of dataset features.

```text
data/feature_catalog.csv
```

Contains:

* Feature groups
* Data types
* Recommended usage
* Leakage risk assessments
* Information about engineered features

These metadata files must be treated as first-class sources of information during EDA.

---

## Dataset Summary

Approximate dataset scale:

* 1.88M+ player-match observations
* 60+ features
* 47,000+ players
* 299 clubs
* 67 competitions
* Multiple countries
* Seasons spanning approximately 2013-2024

The dataset combines:

* Player profiles
* Match participation
* Market valuation data
* International experience
* Advanced football analytics
* Engineered football intelligence features
* Match context

---

## Important Discovery

Based on inspection of train and test schemas:

The test dataset contains features such as:

* minutes_played
* yellow_cards
* red_cards
* home_club_goals
* away_club_goals
* goal_diff_abs

These are not purely pre-match features.

Therefore the competition appears closer to:

```text
Infer whether a player scored
given rich match appearance information.
```

rather than:

```text
Predict before kickoff.
```

This distinction is important when interpreting feature importance and leakage discussions.

Features marked as "high leakage risk" in metadata are not automatically forbidden if they exist in both train and test.

The objective is leaderboard performance under competition rules.

---

## EDA Philosophy

EDA is not performed for visualization.

EDA is performed to answer competition questions.

Every analysis should generate reusable artifacts that future modeling agents can consume.

Avoid one-off investigations that must later be repeated.

Preferred outputs:

```text
artifacts/eda_report.md
artifacts/target_analysis.csv
artifacts/feature_rankings.csv
artifacts/train_test_shift.csv
artifacts/missingness_report.csv
artifacts/leakage_audit.csv
```

The EDA stage should produce competition intelligence, not just charts.

---

## Modeling Philosophy

Assumptions should be validated.

Do not assume:

* Deep learning beats boosting
* Engineered features are useful
* Metadata leakage warnings are correct
* Market value features are predictive
* Missing values are uninformative

Everything must be measured.

---

## Validation Philosophy

Special attention should be given to:

* Temporal leakage
* Repeated players
* Repeated clubs
* Season drift
* Train/test distribution shift

Random splits should not be trusted until investigated.

Validation strategy may become a major source of leaderboard gain.

---

## Success Criteria

The project succeeds when:

1. The dataset is fully understood.
2. Validation reflects leaderboard behavior.
3. High-signal features are identified.
4. Strong single models are built.
5. Blending and ensemble strategies are explored.
6. Domain-driven improvements are investigated.
7. Average Precision is maximized.



Best Hyperparameters Found: {'depth': 8, 'learning_rate': 0.1, 'l2_leaf_reg': 5.0, 'bagging_temperature': 1.0} with Validation AP: 0.69607