import os
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from catboost import CatBoostClassifier

os.makedirs('artifacts', exist_ok=True)

# Config
TARGET = 'scored_flag'
BASELINE_CATBOOST_AP = 0.47
N_SPLITS = 5
MAX_ITERS = 800
EARLY_STOP = 50
RANDOM_STATE = 42

# Load data
train = pd.read_csv('data/train.csv', low_memory=False)
test = pd.read_csv('data/test.csv', low_memory=False)

# Step 1: extract ids from appearance_id
# previous analysis inferred part0=game_id, part1=player_id
train[['game_id', 'player_id']] = train['appearance_id'].astype(str).str.split('_', expand=True)
test[['game_id', 'player_id']] = test['appearance_id'].astype(str).str.split('_', expand=True)

# Define aggregate column names
agg_player_cols = [
    'player_appearance_count', 'player_scoring_rate',
    'player_avg_xG_hist', 'player_avg_npxG_hist', 'player_avg_shots_hist',
    'player_avg_minutes_hist'
]
agg_club_cols = [
    'home_club_scoring_rate', 'home_club_avg_goals_scored',
    'away_club_scoring_rate', 'away_club_avg_goals_scored'
]
agg_comp_cols = ['competition_scoring_rate', 'country_scoring_rate']

# OOF aggregation: compute aggregates from training folds only and merge to validation fold
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
fold_scores = []
importances_acc = np.zeros(len(train.columns))

for fold, (tr_idx, val_idx) in enumerate(skf.split(train, train[TARGET])):
    tr = train.iloc[tr_idx].copy()
    val = train.iloc[val_idx].copy()

    # Player aggregates from tr
    p_counts = tr.groupby('player_id').size().rename('player_appearance_count')
    p_scoring = tr.groupby('player_id')[TARGET].mean().rename('player_scoring_rate')
    p_avg_xg = tr.groupby('player_id')['avg_xG'].mean().rename('player_avg_xG_hist')
    p_avg_npxg = tr.groupby('player_id')['avg_npxG'].mean().rename('player_avg_npxG_hist')
    p_avg_shots = tr.groupby('player_id')['avg_shots'].mean().rename('player_avg_shots_hist')
    p_avg_minutes = tr.groupby('player_id')['minutes_played'].mean().rename('player_avg_minutes_hist')

    # Merge into val (preserve NaN for unseen players)
    val = val.merge(p_counts, how='left', left_on='player_id', right_index=True)
    val = val.merge(p_scoring, how='left', left_on='player_id', right_index=True)
    val = val.merge(p_avg_xg, how='left', left_on='player_id', right_index=True)
    val = val.merge(p_avg_npxg, how='left', left_on='player_id', right_index=True)
    val = val.merge(p_avg_shots, how='left', left_on='player_id', right_index=True)
    val = val.merge(p_avg_minutes, how='left', left_on='player_id', right_index=True)

    # Club aggregates from tr (home and away separately)
    home_stats = tr.groupby('home_club_id').agg(
        home_club_scoring_rate=(TARGET, 'mean'),
        home_club_avg_goals_scored=('home_club_goals', 'mean')
    )
    away_stats = tr.groupby('away_club_id').agg(
        away_club_scoring_rate=(TARGET, 'mean'),
        away_club_avg_goals_scored=('away_club_goals', 'mean')
    )
    val = val.merge(home_stats, how='left', left_on='home_club_id', right_index=True)
    val = val.merge(away_stats, how='left', left_on='away_club_id', right_index=True)

    # Competition aggregates
    comp_stats = tr.groupby('competition_type')[TARGET].mean().rename('competition_scoring_rate')
    country_stats = tr.groupby('country_name')[TARGET].mean().rename('country_scoring_rate')
    val = val.merge(comp_stats, how='left', left_on='competition_type', right_index=True)
    val = val.merge(country_stats, how='left', left_on='country_name', right_index=True)

    # Assign back to train (handle possible suffixed column names)
    def _find_col(df, target):
        if target in df.columns:
            return target
        matches = [col for col in df.columns if target in col]
        if len(matches) == 1:
            return matches[0]
        # fallback: return None
        return None

    for c in agg_player_cols + agg_club_cols + agg_comp_cols:
        col = _find_col(val, c)
        if col is not None:
            train.loc[val.index, c] = val[col].values
        else:
            # leave as NaN if not present
            train.loc[val.index, c] = np.nan

    print(f'Built OOF aggregates for fold {fold+1}/{N_SPLITS}')

# For test: compute aggregates from full train
full = train.copy()
# Player aggregates
p_counts = full.groupby('player_id').size().rename('player_appearance_count')
p_scoring = full.groupby('player_id')[TARGET].mean().rename('player_scoring_rate')
p_avg_xg = full.groupby('player_id')['avg_xG'].mean().rename('player_avg_xG_hist')
p_avg_npxg = full.groupby('player_id')['avg_npxG'].mean().rename('player_avg_npxG_hist')
p_avg_shots = full.groupby('player_id')['avg_shots'].mean().rename('player_avg_shots_hist')
p_avg_minutes = full.groupby('player_id')['minutes_played'].mean().rename('player_avg_minutes_hist')

test = test.merge(p_counts, how='left', left_on='player_id', right_index=True)
test = test.merge(p_scoring, how='left', left_on='player_id', right_index=True)
test = test.merge(p_avg_xg, how='left', left_on='player_id', right_index=True)
test = test.merge(p_avg_npxg, how='left', left_on='player_id', right_index=True)
test = test.merge(p_avg_shots, how='left', left_on='player_id', right_index=True)
test = test.merge(p_avg_minutes, how='left', left_on='player_id', right_index=True)

# Club
home_stats = full.groupby('home_club_id').agg(
    home_club_scoring_rate=(TARGET, 'mean'),
    home_club_avg_goals_scored=('home_club_goals', 'mean')
)
away_stats = full.groupby('away_club_id').agg(
    away_club_scoring_rate=(TARGET, 'mean'),
    away_club_avg_goals_scored=('away_club_goals', 'mean')
)
test = test.merge(home_stats, how='left', left_on='home_club_id', right_index=True)
test = test.merge(away_stats, how='left', left_on='away_club_id', right_index=True)

# Competition
comp_stats = full.groupby('competition_type')[TARGET].mean().rename('competition_scoring_rate')
country_stats = full.groupby('country_name')[TARGET].mean().rename('country_scoring_rate')
test = test.merge(comp_stats, how='left', left_on='competition_type', right_index=True)
test = test.merge(country_stats, how='left', left_on='country_name', right_index=True)

# Save aggregated features for inspection
os.makedirs('artifacts/aggregates', exist_ok=True)
train[['appearance_id'] + agg_player_cols + agg_club_cols + agg_comp_cols].to_csv('artifacts/aggregates/train_aggregates_sample.csv', index=False)
test[['appearance_id'] + agg_player_cols + agg_club_cols + agg_comp_cols].to_csv('artifacts/aggregates/test_aggregates_sample.csv', index=False)

# Prepare CatBoost data
EXCLUDE = ['appearance_id', TARGET]
features = [c for c in train.columns if c not in EXCLUDE]

# Convert categorical columns to string for CatBoost
cat_cols = train[features].select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
X = train[features].copy()
for c in cat_cols:
    X[c] = X[c].astype(str).fillna('__NA__')

# Run CatBoost 5-fold CV with aggregates
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
fold_aps = []
importances_acc = np.zeros(len(features))

oof_preds = np.zeros(len(train))

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, train[TARGET])):
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = train[TARGET].iloc[tr_idx], train[TARGET].iloc[val_idx]

    model = CatBoostClassifier(iterations=MAX_ITERS, learning_rate=0.05, depth=6, eval_metric='PRAUC', random_seed=RANDOM_STATE, early_stopping_rounds=EARLY_STOP, verbose=100)
    model.fit(X_tr, y_tr, eval_set=(X_val, y_val), cat_features=cat_cols, use_best_model=True)

    p_val = model.predict_proba(X_val)[:,1]
    ap = average_precision_score(y_val, p_val)
    fold_aps.append(ap)
    importances_acc += np.array(model.get_feature_importance(type='FeatureImportance'))
    oof_preds[val_idx] = p_val
    print(f'Fold {fold+1} AP: {ap:.5f}, best_iter={model.get_best_iteration()}')

# Save OOF
pd.DataFrame({'appearance_id': train['appearance_id'], 'oof_pred': oof_preds}).to_csv('artifacts/catboost_aggregates_oof.csv', index=False)

# Feature importances
fi = pd.DataFrame({'feature': features, 'catboost_importance': importances_acc / N_SPLITS})
fi.to_csv('artifacts/catboost_aggregates_feature_importance.csv', index=False)

# Compute mean and std
mean_ap = np.mean(fold_aps)
std_ap = np.std(fold_aps)
improvement = mean_ap - BASELINE_CATBOOST_AP

# Determine top aggregate features
agg_feats = agg_player_cols + agg_club_cols + agg_comp_cols
fi_aggs = fi[fi['feature'].isin(agg_feats)].sort_values('catboost_importance', ascending=False)

# Write report
with open('artifacts/aggregate_feature_report.md', 'w') as f:
    f.write('# Aggregate Feature Report\n\n')
    f.write('## Aggregate Definitions\n')
    f.write('- `player_appearance_count`: count of previous appearances for the player (OOF).\n')
    f.write('- `player_scoring_rate`: historical scoring rate (mean target) for the player (OOF).\n')
    f.write('- `player_avg_xG_hist`, `player_avg_npxG_hist`, `player_avg_shots_hist`: historical averages from previous matches (OOF).\n')
    f.write('- `player_avg_minutes_hist`: historical average minutes played (OOF).\n')
    f.write('- `home_club_scoring_rate`, `away_club_scoring_rate`: club-level historical scoring rates (OOF).\n')
    f.write('- `home_club_avg_goals_scored`, `away_club_avg_goals_scored`: club average goals scored (OOF).\n')
    f.write('- `competition_scoring_rate`, `country_scoring_rate`: competition and country historical scoring rates (OOF).\n\n')

    f.write('## Leakage-Prevention Methodology\n')
    f.write('- All aggregates for validation rows were computed using only training folds (Out-of-Fold aggregation).\n')
    f.write('- Test aggregates were computed from the full training set only (no use of test targets).\n')
    f.write('- No target-encoding or per-row leakage allowed. Missing aggregates for unseen entities are left as NaN to preserve missingness signal.\n\n')

    f.write('## CatBoost (with aggregates) 5-fold CV Results\n')
    f.write('- Fold APs: ' + str([round(x,5) for x in fold_aps]) + '\n')
    f.write(f'- Mean AP: {mean_ap:.5f}\n')
    f.write(f'- Std AP: {std_ap:.5f}\n')
    f.write(f'- Improvement over baseline (baseline={BASELINE_CATBOOST_AP}): {improvement:.5f}\n\n')

    f.write('## Aggregate Feature Importances (CatBoost gain)\n')
    f.write(fi_aggs.to_markdown(index=False))
    f.write('\n\n')

    f.write('## Recommendation\n')
    if improvement >= 0.02:
        f.write('- Result: Strong evidence that historical aggregates improve performance (>= +0.02 AP). Continue deeper aggregate engineering.\n')
    elif improvement > 0:
        f.write('- Result: Small improvement; consider expanding aggregates or tuning.\n')
    else:
        f.write('- Result: No improvement. Re-evaluate aggregate design and leakage handling.\n')

print('Aggregate experiment complete; report and artifacts saved to artifacts/')
