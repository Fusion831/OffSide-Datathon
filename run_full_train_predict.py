import os
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier

os.makedirs('artifacts', exist_ok=True)

# Config
ITERATIONS = 797
LEARNING_RATE = 0.05
DEPTH = 6
RANDOM_STATE = 42
TARGET = 'scored_flag'

print('Loading data...')
train = pd.read_csv('data/train.csv', low_memory=False)
sample = pd.read_csv('data/sample_submission.csv', low_memory=False)

# Extract ids
train[['game_id', 'player_id']] = train['appearance_id'].astype(str).str.split('_', expand=True)
sample[['game_id', 'player_id']] = sample['appearance_id'].astype(str).str.split('_', expand=True)

print('Computing full-train aggregates...')
full = train.copy()

# Player aggregates
p_counts = full.groupby('player_id').size().rename('player_appearance_count')
p_scoring = full.groupby('player_id')[TARGET].mean().rename('player_scoring_rate')
p_avg_xg = full.groupby('player_id')['avg_xG'].mean().rename('player_avg_xG_hist')
p_avg_npxg = full.groupby('player_id')['avg_npxG'].mean().rename('player_avg_npxG_hist')
p_avg_shots = full.groupby('player_id')['avg_shots'].mean().rename('player_avg_shots_hist')
p_avg_minutes = full.groupby('player_id')['minutes_played'].mean().rename('player_avg_minutes_hist')

sample = sample.merge(p_counts, how='left', left_on='player_id', right_index=True)
sample = sample.merge(p_scoring, how='left', left_on='player_id', right_index=True)
sample = sample.merge(p_avg_xg, how='left', left_on='player_id', right_index=True)
sample = sample.merge(p_avg_npxg, how='left', left_on='player_id', right_index=True)
sample = sample.merge(p_avg_shots, how='left', left_on='player_id', right_index=True)
sample = sample.merge(p_avg_minutes, how='left', left_on='player_id', right_index=True)

# Club aggregates
home_stats = full.groupby('home_club_id').agg(
    home_club_scoring_rate=(TARGET, 'mean'),
    home_club_avg_goals_scored=('home_club_goals', 'mean')
)
away_stats = full.groupby('away_club_id').agg(
    away_club_scoring_rate=(TARGET, 'mean'),
    away_club_avg_goals_scored=('away_club_goals', 'mean')
)
if 'home_club_id' in sample.columns:
    sample = sample.merge(home_stats, how='left', left_on='home_club_id', right_index=True)
if 'away_club_id' in sample.columns:
    sample = sample.merge(away_stats, how='left', left_on='away_club_id', right_index=True)

# Competition
comp_stats = full.groupby('competition_type')[TARGET].mean().rename('competition_scoring_rate')
country_stats = full.groupby('country_name')[TARGET].mean().rename('country_scoring_rate')
if 'competition_type' in sample.columns:
    sample = sample.merge(comp_stats, how='left', left_on='competition_type', right_index=True)
if 'country_name' in sample.columns:
    sample = sample.merge(country_stats, how='left', left_on='country_name', right_index=True)

print('Merging aggregates into train...')
train = train.merge(p_counts, how='left', left_on='player_id', right_index=True)
train = train.merge(p_scoring, how='left', left_on='player_id', right_index=True)
train = train.merge(p_avg_xg, how='left', left_on='player_id', right_index=True)
train = train.merge(p_avg_npxg, how='left', left_on='player_id', right_index=True)
train = train.merge(p_avg_shots, how='left', left_on='player_id', right_index=True)
train = train.merge(p_avg_minutes, how='left', left_on='player_id', right_index=True)
train = train.merge(home_stats, how='left', left_on='home_club_id', right_index=True)
train = train.merge(away_stats, how='left', left_on='away_club_id', right_index=True)
train = train.merge(comp_stats, how='left', left_on='competition_type', right_index=True)
train = train.merge(country_stats, how='left', left_on='country_name', right_index=True)

# Prepare features
EXCLUDE = ['appearance_id', TARGET]
features = [c for c in train.columns if c not in EXCLUDE]

# Align sample columns: ensure features exist in sample (create NaN if missing)
for c in features:
    if c not in sample.columns:
        sample[c] = np.nan

# Convert categorical columns to strings
cat_cols = train[features].select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
X = train[features].copy()
X_test = sample[features].copy()
for c in cat_cols:
    X[c] = X[c].astype(str).fillna('__NA__')
    X_test[c] = X_test[c].astype(str).fillna('__NA__')

y = train[TARGET].values

print(f'Training CatBoost on full data with {ITERATIONS} iterations...')
model = CatBoostClassifier(iterations=ITERATIONS, learning_rate=LEARNING_RATE, depth=DEPTH,
                           eval_metric='PRAUC', random_seed=RANDOM_STATE, verbose=100)
model.fit(X, y, cat_features=cat_cols)

print('Predicting sample submission...')
preds = model.predict_proba(X_test)[:, 1]

out = sample[['appearance_id']].copy()
out['scored_flag'] = preds
out.to_csv('artifacts/sample_submission_predictions.csv', index=False)

# Save model
model.save_model('artifacts/catboost_full_model.cbm')

print('Done. Predictions saved to artifacts/sample_submission_predictions.csv')
