import os
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier

os.makedirs('artifacts', exist_ok=True)

# Config
ITERATIONS = 1200
LEARNING_RATE = 0.05
DEPTH = 6
RANDOM_STATE = 42
TARGET = 'scored_flag'
N_SPLITS = 5

print('Loading train and test data...')
train = pd.read_csv('data/train.csv', low_memory=False)
test = pd.read_csv('data/test.csv', low_memory=False)

# Extract ids from appearance_id
train[['game_id', 'player_id']] = train['appearance_id'].astype(str).str.split('_', expand=True)
test[['game_id', 'player_id']] = test['appearance_id'].astype(str).str.split('_', expand=True)

# Define aggregate columns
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
all_agg_cols = agg_player_cols + agg_club_cols + agg_comp_cols

# Initialize aggregate columns to NaN in train
for c in all_agg_cols:
    train[c] = np.nan

print('Computing Out-of-Fold (OOF) aggregates on train set...')
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

for fold, (tr_idx, val_idx) in enumerate(skf.split(train, train[TARGET])):
    tr = train.iloc[tr_idx]
    
    # 1. Player aggregates
    p_counts = tr.groupby('player_id').size()
    p_scoring = tr.groupby('player_id')[TARGET].mean()
    p_avg_xg = tr.groupby('player_id')['avg_xG'].mean()
    p_avg_npxg = tr.groupby('player_id')['avg_npxG'].mean()
    p_avg_shots = tr.groupby('player_id')['avg_shots'].mean()
    p_avg_minutes = tr.groupby('player_id')['minutes_played'].mean()
    
    train.loc[val_idx, 'player_appearance_count'] = train.loc[val_idx, 'player_id'].map(p_counts)
    train.loc[val_idx, 'player_scoring_rate'] = train.loc[val_idx, 'player_id'].map(p_scoring)
    train.loc[val_idx, 'player_avg_xG_hist'] = train.loc[val_idx, 'player_id'].map(p_avg_xg)
    train.loc[val_idx, 'player_avg_npxG_hist'] = train.loc[val_idx, 'player_id'].map(p_avg_npxg)
    train.loc[val_idx, 'player_avg_shots_hist'] = train.loc[val_idx, 'player_id'].map(p_avg_shots)
    train.loc[val_idx, 'player_avg_minutes_hist'] = train.loc[val_idx, 'player_id'].map(p_avg_minutes)
    
    # 2. Club aggregates
    home_scoring = tr.groupby('home_club_id')[TARGET].mean()
    home_goals = tr.groupby('home_club_id')['home_club_goals'].mean()
    away_scoring = tr.groupby('away_club_id')[TARGET].mean()
    away_goals = tr.groupby('away_club_id')['away_club_goals'].mean()
    
    train.loc[val_idx, 'home_club_scoring_rate'] = train.loc[val_idx, 'home_club_id'].map(home_scoring)
    train.loc[val_idx, 'home_club_avg_goals_scored'] = train.loc[val_idx, 'home_club_id'].map(home_goals)
    train.loc[val_idx, 'away_club_scoring_rate'] = train.loc[val_idx, 'away_club_id'].map(away_scoring)
    train.loc[val_idx, 'away_club_avg_goals_scored'] = train.loc[val_idx, 'away_club_id'].map(away_goals)
    
    # 3. Competition aggregates
    comp_scoring = tr.groupby('competition_type')[TARGET].mean()
    country_scoring = tr.groupby('country_name')[TARGET].mean()
    
    train.loc[val_idx, 'competition_scoring_rate'] = train.loc[val_idx, 'competition_type'].map(comp_scoring)
    train.loc[val_idx, 'country_scoring_rate'] = train.loc[val_idx, 'country_name'].map(country_scoring)
    
    print(f'Fold {fold+1}/{N_SPLITS} complete.')

print('Computing test aggregates using full train set...')
# Player aggregates on full train
p_counts = train.groupby('player_id').size()
p_scoring = train.groupby('player_id')[TARGET].mean()
p_avg_xg = train.groupby('player_id')['avg_xG'].mean()
p_avg_npxg = train.groupby('player_id')['avg_npxG'].mean()
p_avg_shots = train.groupby('player_id')['avg_shots'].mean()
p_avg_minutes = train.groupby('player_id')['minutes_played'].mean()

# Club aggregates on full train
home_scoring = train.groupby('home_club_id')[TARGET].mean()
home_goals = train.groupby('home_club_id')['home_club_goals'].mean()
away_scoring = train.groupby('away_club_id')[TARGET].mean()
away_goals = train.groupby('away_club_id')['away_club_goals'].mean()

# Competition aggregates on full train
comp_scoring = train.groupby('competition_type')[TARGET].mean()
country_scoring = train.groupby('country_name')[TARGET].mean()

# Map to test dataframe
test['player_appearance_count'] = test['player_id'].map(p_counts)
test['player_scoring_rate'] = test['player_id'].map(p_scoring)
test['player_avg_xG_hist'] = test['player_id'].map(p_avg_xg)
test['player_avg_npxG_hist'] = test['player_id'].map(p_avg_npxg)
test['player_avg_shots_hist'] = test['player_id'].map(p_avg_shots)
test['player_avg_minutes_hist'] = test['player_id'].map(p_avg_minutes)

test['home_club_scoring_rate'] = test['home_club_id'].map(home_scoring)
test['home_club_avg_goals_scored'] = test['home_club_id'].map(home_goals)
test['away_club_scoring_rate'] = test['away_club_id'].map(away_scoring)
test['away_club_avg_goals_scored'] = test['away_club_id'].map(away_goals)

test['competition_scoring_rate'] = test['competition_type'].map(comp_scoring)
test['country_scoring_rate'] = test['country_name'].map(country_scoring)

# Prepare features list
EXCLUDE = ['appearance_id', TARGET]
features = [c for c in train.columns if c not in EXCLUDE]
print(f'Final training features count: {len(features)}')

X = train[features].copy()
y = train[TARGET].copy()
X_test = test[features].copy()

# Identify categorical columns
cat_cols = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
for c in X.select_dtypes(include=['int64', 'int32']).columns:
    if X[c].nunique() < 50 and c not in cat_cols:
        cat_cols.append(c)

print(f'Number of categorical columns: {len(cat_cols)}')

# Preprocess categorical columns
for c in cat_cols:
    X[c] = X[c].astype(str).fillna('__NA__')
    X_test[c] = X_test[c].astype(str).fillna('__NA__')

# Fill remaining NaNs in numeric columns with a sentinel
for c in X.columns:
    if X[c].isnull().any():
        if X[c].dtype.kind in 'fiu':
            sentinel = -999999
            X[c] = X[c].fillna(sentinel)
            X_test[c] = X_test[c].fillna(sentinel)
        else:
            X[c] = X[c].astype(str).fillna('__NA__')
            X_test[c] = X_test[c].astype(str).fillna('__NA__')

print('Training CatBoost on full train data with OOF aggregates using GPU...')
model = CatBoostClassifier(
    iterations=ITERATIONS,
    learning_rate=LEARNING_RATE,
    depth=DEPTH,
    eval_metric='PRAUC',
    random_seed=RANDOM_STATE,
    task_type='GPU',
    verbose=100
)
model.fit(X, y, cat_features=cat_cols)

print('Predicting on test set...')
preds = model.predict_proba(X_test)[:, 1]

# Check output alignment
submission = pd.read_csv('data/sample_submission.csv', low_memory=False)
assert len(submission) == len(preds), "Prediction length mismatch!"

out = submission[['appearance_id']].copy()
out['scored_flag'] = preds

# Save predictions
out.to_csv('artifacts/phase1_aggregates_predictions.csv', index=False)
out.to_csv('artifacts/sample_submission_predictions.csv', index=False)

print('Phase 1 corrected predictions saved successfully to artifacts/phase1_aggregates_predictions.csv and artifacts/sample_submission_predictions.csv')
