import os
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from catboost import CatBoostClassifier

os.makedirs('artifacts', exist_ok=True)

# Config (quick validation)
TARGET = 'scored_flag'
N_SPLITS = 3
MAX_ITERS = 300
EARLY_STOP = 50
RANDOM_STATE = 42
BASELINE_CATBOOST_AP = 0.47

print('Loading data...')
train = pd.read_csv('data/train.csv', low_memory=False)
test = pd.read_csv('data/test.csv', low_memory=False)

# Ensure date is datetime
train['date'] = pd.to_datetime(train['date'])
test['date'] = pd.to_datetime(test['date'])

# Extract ids
train[['game_id', 'player_id']] = train['appearance_id'].astype(str).str.split('_', expand=True)
test[['game_id', 'player_id']] = test['appearance_id'].astype(str).str.split('_', expand=True)

# Feature name lists
season_cols = [
    'player_season_appearance_count', 'player_season_scoring_rate',
    'player_season_avg_xG', 'player_season_avg_npxG',
    'player_season_avg_shots', 'player_season_avg_minutes'
]

form_cols = [
    'player_last5_scoring_rate', 'player_last10_scoring_rate',
    'player_last5_avg_xG', 'player_last10_avg_xG',
    'player_last5_avg_npxG', 'player_last10_avg_npxG',
    'player_last5_avg_shots', 'player_last10_avg_shots'
]

trend_cols = ['player_xG_trend_last5', 'player_xG_trend_last10']

opponent_cols = ['opponent_conceding_rate', 'opponent_avg_goals_allowed', 'opponent_goal_environment']

relative_cols = ['player_vs_position_scoring_rate', 'player_vs_position_xG_rate', 'player_vs_position_shot_rate']

all_new_cols = season_cols + form_cols + trend_cols + opponent_cols + relative_cols

for c in all_new_cols:
    train[c] = np.nan

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
fold_scores = []
importances = None
oof_preds = np.zeros(len(train))

print('Building OOF features fold-by-fold...')
for fold, (tr_idx, val_idx) in enumerate(skf.split(train, train[TARGET])):
    tr = train.iloc[tr_idx].copy()
    val = train.iloc[val_idx].copy()

    # Season-level aggregates from tr
    season_grp = tr.groupby(['player_id', 'season'])
    p_season_count = season_grp.size().rename('player_season_appearance_count')
    p_season_scoring = season_grp[TARGET].mean().rename('player_season_scoring_rate')
    p_season_xg = season_grp['avg_xG'].mean().rename('player_season_avg_xG')
    p_season_npxg = season_grp['avg_npxG'].mean().rename('player_season_avg_npxG')
    p_season_shots = season_grp['avg_shots'].mean().rename('player_season_avg_shots')
    p_season_minutes = season_grp['minutes_played'].mean().rename('player_season_avg_minutes')

    # Merge season aggs to val
    val = val.merge(p_season_count, how='left', left_on=['player_id', 'season'], right_index=True)
    val = val.merge(p_season_scoring, how='left', left_on=['player_id', 'season'], right_index=True)
    val = val.merge(p_season_xg, how='left', left_on=['player_id', 'season'], right_index=True)
    val = val.merge(p_season_npxg, how='left', left_on=['player_id', 'season'], right_index=True)
    val = val.merge(p_season_shots, how='left', left_on=['player_id', 'season'], right_index=True)
    val = val.merge(p_season_minutes, how='left', left_on=['player_id', 'season'], right_index=True)

    # Form features: compute rolling stats on tr per player
    tr_sorted = tr.sort_values(['player_id', 'date'])
    grp = tr_sorted.groupby('player_id')
    tr_sorted['r5_scoring'] = grp[TARGET].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
    tr_sorted['r10_scoring'] = grp[TARGET].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
    tr_sorted['r5_xg'] = grp['avg_xG'].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
    tr_sorted['r10_xg'] = grp['avg_xG'].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
    tr_sorted['r5_npxg'] = grp['avg_npxG'].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
    tr_sorted['r10_npxg'] = grp['avg_npxG'].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
    tr_sorted['r5_shots'] = grp['avg_shots'].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
    tr_sorted['r10_shots'] = grp['avg_shots'].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)

    # For val rows, get the most recent tr row per player before val.date using grouped merge_asof
    tr_sorted = tr_sorted.sort_values(['player_id', 'date'])
    val = val.sort_values(['player_id', 'date'])

    # grouped asof join because pandas requires fully sorted left keys
    def grouped_asof_join(left, right, by_col, on_col, right_cols):
        parts = []
        for key, left_grp in left.groupby(by_col, sort=False):
            right_grp = right[right[by_col] == key]
            if right_grp.empty:
                # create empty columns
                for rc in right_cols:
                    left_grp[rc] = np.nan
                parts.append(left_grp)
                continue
            merged = pd.merge_asof(left_grp, right_grp[[on_col] + right_cols], on=on_col, direction='backward')
            parts.append(merged)
        return pd.concat(parts).sort_index()

    val = grouped_asof_join(val, tr_sorted, 'player_id', 'date', ['r5_scoring', 'r10_scoring', 'r5_xg', 'r10_xg', 'r5_npxg', 'r10_npxg', 'r5_shots', 'r10_shots'])

    # Rename merged rolling columns to match desired names
    val = val.rename(columns={
        'r5_scoring': 'player_last5_scoring_rate', 'r10_scoring': 'player_last10_scoring_rate',
        'r5_xg': 'player_last5_avg_xG', 'r10_xg': 'player_last10_avg_xG',
        'r5_npxg': 'player_last5_avg_npxG', 'r10_npxg': 'player_last10_avg_npxG',
        'r5_shots': 'player_last5_avg_shots', 'r10_shots': 'player_last10_avg_shots'
    })

    # Trend features: compare last5 / career (career computed from tr)
    career_xg = tr.groupby('player_id')['avg_xG'].mean().rename('career_avg_xG')
    val = val.merge(career_xg, how='left', left_on='player_id', right_index=True)
    val['player_xG_trend_last5'] = val['player_last5_avg_xG'] / val['career_avg_xG']
    val['player_xG_trend_last10'] = val['player_last10_avg_xG'] / val['career_avg_xG']

    # Opponent context: determine opponent club id for tr then compute conceded stats from tr
    tr['opponent_club_id'] = np.where(tr['home_away'] == 'home', tr['away_club_id'], tr['home_club_id'])
    tr['conceded'] = np.where(tr['home_away'] == 'home', tr['away_club_goals'], tr['home_club_goals'])
    opp_stats = tr.groupby('opponent_club_id').agg(opponent_conceding_rate=('conceded', 'mean'), opponent_avg_goals_allowed=('conceded', 'mean'))
    tr['total_goals'] = tr['home_club_goals'] + tr['away_club_goals']
    opp_env = tr.groupby('opponent_club_id')['total_goals'].mean().rename('opponent_goal_environment')
    opp_stats = opp_stats.merge(opp_env, left_index=True, right_index=True)

    # For val, compute opponent id and merge opponent stats
    val['opponent_club_id'] = np.where(val['home_away'] == 'home', val['away_club_id'], val['home_club_id'])
    val = val.merge(opp_stats, how='left', left_on='opponent_club_id', right_index=True)

    # Relative strength: player vs position averages computed on tr
    pos_avg = tr.groupby('position').agg(
        pos_scoring_rate=(TARGET, 'mean'), pos_avg_xG=('avg_xG', 'mean'), pos_avg_shots=('avg_shots', 'mean')
    )
    val = val.merge(pos_avg, how='left', left_on='position', right_index=True)
    val['player_vs_position_scoring_rate'] = val['player_season_scoring_rate'] - val['pos_scoring_rate']
    val['player_vs_position_xG_rate'] = val['player_season_avg_xG'] - val['pos_avg_xG']
    val['player_vs_position_shot_rate'] = val['player_season_avg_shots'] - val['pos_avg_shots']

    # Assign created columns back to train
    for c in all_new_cols:
        if c in val.columns:
            train.loc[val.index, c] = val[c].values
        else:
            train.loc[val.index, c] = np.nan

    print(f'Built Phase2 OOF features for fold {fold+1}/{N_SPLITS}')

# Build test features from full train (historical-only)
print('Building test features from full training set...')
full = train.copy()
full = full.sort_values(['player_id', 'date'])

# season aggs
fg = full.groupby(['player_id', 'season'])
test = test.merge(fg.size().rename('player_season_appearance_count'), how='left', left_on=['player_id', 'season'], right_index=True)
test = test.merge(fg[TARGET].mean().rename('player_season_scoring_rate'), how='left', left_on=['player_id', 'season'], right_index=True)
test = test.merge(fg['avg_xG'].mean().rename('player_season_avg_xG'), how='left', left_on=['player_id', 'season'], right_index=True)
test = test.merge(fg['avg_npxG'].mean().rename('player_season_avg_npxG'), how='left', left_on=['player_id', 'season'], right_index=True)
test = test.merge(fg['avg_shots'].mean().rename('player_season_avg_shots'), how='left', left_on=['player_id', 'season'], right_index=True)
test = test.merge(fg['minutes_played'].mean().rename('player_season_avg_minutes'), how='left', left_on=['player_id', 'season'], right_index=True)

# rolling stats on full
grp = full.groupby('player_id')
full['r5_scoring'] = grp[TARGET].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
full['r10_scoring'] = grp[TARGET].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
full['r5_xg'] = grp['avg_xG'].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
full['r10_xg'] = grp['avg_xG'].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
full['r5_npxg'] = grp['avg_npxG'].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
full['r10_npxg'] = grp['avg_npxG'].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
full['r5_shots'] = grp['avg_shots'].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
full['r10_shots'] = grp['avg_shots'].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)

full = full.sort_values(['player_id', 'date'])
test = test.sort_values(['player_id', 'date'])

def grouped_asof_join(left, right, by_col, on_col, right_cols):
    parts = []
    for key, left_grp in left.groupby(by_col, sort=False):
        right_grp = right[right[by_col] == key]
        if right_grp.empty:
            for rc in right_cols:
                left_grp[rc] = np.nan
            parts.append(left_grp)
            continue
        merged = pd.merge_asof(left_grp, right_grp[[on_col] + right_cols], on=on_col, direction='backward')
        parts.append(merged)
    return pd.concat(parts).sort_index()

test = grouped_asof_join(test, full, 'player_id', 'date', ['r5_scoring', 'r10_scoring', 'r5_xg', 'r10_xg', 'r5_npxg', 'r10_npxg', 'r5_shots', 'r10_shots'])
test = test.rename(columns={
    'r5_scoring': 'player_last5_scoring_rate', 'r10_scoring': 'player_last10_scoring_rate',
    'r5_xg': 'player_last5_avg_xG', 'r10_xg': 'player_last10_avg_xG',
    'r5_npxg': 'player_last5_avg_npxG', 'r10_npxg': 'player_last10_avg_npxG',
    'r5_shots': 'player_last5_avg_shots', 'r10_shots': 'player_last10_avg_shots'
})

# career avg
career_xg = full.groupby('player_id')['avg_xG'].mean().rename('career_avg_xG')
test = test.merge(career_xg, how='left', left_on='player_id', right_index=True)
test['player_xG_trend_last5'] = test['player_last5_avg_xG'] / test['career_avg_xG']
test['player_xG_trend_last10'] = test['player_last10_avg_xG'] / test['career_avg_xG']

# opponent stats from full
full['opponent_club_id'] = np.where(full['home_away'] == 'home', full['away_club_id'], full['home_club_id'])
full['conceded'] = np.where(full['home_away'] == 'home', full['away_club_goals'], full['home_club_goals'])
opp_stats = full.groupby('opponent_club_id').agg(opponent_conceding_rate=('conceded', 'mean'), opponent_avg_goals_allowed=('conceded', 'mean'))
full['total_goals'] = full['home_club_goals'] + full['away_club_goals']
opp_env = full.groupby('opponent_club_id')['total_goals'].mean().rename('opponent_goal_environment')
opp_stats = opp_stats.merge(opp_env, left_index=True, right_index=True)
test['opponent_club_id'] = np.where(test['home_away'] == 'home', test['away_club_id'], test['home_club_id'])
test = test.merge(opp_stats, how='left', left_on='opponent_club_id', right_index=True)

# relative strength on full
pos_avg = full.groupby('position').agg(pos_scoring_rate=(TARGET, 'mean'), pos_avg_xG=('avg_xG', 'mean'), pos_avg_shots=('avg_shots', 'mean'))
test = test.merge(pos_avg, how='left', left_on='position', right_index=True)
test['player_vs_position_scoring_rate'] = test['player_season_scoring_rate'] - test['pos_scoring_rate']
test['player_vs_position_xG_rate'] = test['player_season_avg_xG'] - test['pos_avg_xG']
test['player_vs_position_shot_rate'] = test['player_season_avg_shots'] - test['pos_avg_shots']

# Save sample aggregate snapshots
os.makedirs('artifacts/phase2', exist_ok=True)
train[['appearance_id'] + all_new_cols].head(2000).to_csv('artifacts/phase2/train_phase2_sample.csv', index=False)
test[['appearance_id'] + all_new_cols].head(2000).to_csv('artifacts/phase2/test_phase2_sample.csv', index=False)

print('Running quick CatBoost 3-fold CV to validate phase2 features...')
EXCLUDE = ['appearance_id', TARGET]
features = [c for c in train.columns if c not in EXCLUDE]
cat_cols = train[features].select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
X = train[features].copy()
for c in cat_cols:
    X[c] = X[c].astype(str).fillna('__NA__')

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
fold_aps = []
importances_acc = np.zeros(len(features))
oof = np.zeros(len(train))

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, train[TARGET])):
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = train[TARGET].iloc[tr_idx], train[TARGET].iloc[val_idx]

    model = CatBoostClassifier(iterations=MAX_ITERS, learning_rate=0.05, depth=6, eval_metric='PRAUC', random_seed=RANDOM_STATE, early_stopping_rounds=EARLY_STOP, verbose=100)
    model.fit(X_tr, y_tr, eval_set=(X_val, y_val), cat_features=cat_cols, use_best_model=True)

    p_val = model.predict_proba(X_val)[:, 1]
    ap = average_precision_score(y_val, p_val)
    fold_aps.append(ap)
    importances_acc += np.array(model.get_feature_importance(type='FeatureImportance'))
    oof[val_idx] = p_val
    print(f'Fold {fold+1} AP: {ap:.5f}, best_iter={model.get_best_iteration()}')

# Save results and report
pd.DataFrame({'appearance_id': train['appearance_id'], 'oof_pred': oof}).to_csv('artifacts/phase2/phase2_oof.csv', index=False)
fi = pd.DataFrame({'feature': features, 'importance': importances_acc / N_SPLITS}).sort_values('importance', ascending=False)
fi.to_csv('artifacts/phase2/phase2_feature_importances.csv', index=False)

mean_ap = np.mean(fold_aps)
std_ap = np.std(fold_aps)
improvement = mean_ap - BASELINE_CATBOOST_AP

with open('artifacts/phase2_aggregate_report.md', 'w') as f:
    f.write('# Phase 2 Aggregate Report\n\n')
    f.write('## Feature Definitions\n')
    for line in season_cols:
        f.write(f'- `{line}`: season-level historical aggregate for (player_id, season)\n')
    f.write('\n')
    f.write('## Leakage Prevention\n')
    f.write('- All validation fold features were computed using only training-fold rows (Out-of-Fold aggregation).\n')
    f.write('- Test features computed from full training set only (no access to test targets).\n\n')
    f.write('## CV Results\n')
    f.write(f'- Fold APs: { [round(x,5) for x in fold_aps] }\n')
    f.write(f'- Mean AP: {mean_ap:.5f}\n')
    f.write(f'- Std AP: {std_ap:.5f}\n')
    f.write(f'- Improvement vs Phase1 baseline ({BASELINE_CATBOOST_AP}): {improvement:.5f}\n\n')
    f.write('## Top Phase2 Features\n')
    f.write(fi.head(20).to_markdown(index=False))
    f.write('\n\n')
    if improvement >= 0.01:
        f.write('## Recommendation: Strong improvement — continue Phase 3 focusing on temporal features.\n')
    elif improvement >= 0.003:
        f.write('## Recommendation: Moderate improvement — expand form windows and tune.\n')
    else:
        f.write('## Recommendation: Weak or no improvement — deprioritize deep temporal aggregates.\n')

print('Phase2 experiment complete. Report at artifacts/phase2_aggregate_report.md')
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from catboost import CatBoostClassifier

os.makedirs('artifacts', exist_ok=True)

# Config (quick validation)
TARGET = 'scored_flag'
N_SPLITS = 3
MAX_ITERS = 300
EARLY_STOP = 50
RANDOM_STATE = 42
BASELINE_CATBOOST_AP = 0.47

print('Loading data...')
train = pd.read_csv('data/train.csv', low_memory=False)
test = pd.read_csv('data/test.csv', low_memory=False)

# Ensure date is datetime
train['date'] = pd.to_datetime(train['date'])
test['date'] = pd.to_datetime(test['date'])

# Extract ids
train[['game_id', 'player_id']] = train['appearance_id'].astype(str).str.split('_', expand=True)
test[['game_id', 'player_id']] = test['appearance_id'].astype(str).str.split('_', expand=True)

# Feature name lists
season_cols = [
    'player_season_appearance_count', 'player_season_scoring_rate',
    'player_season_avg_xG', 'player_season_avg_npxG',
    'player_season_avg_shots', 'player_season_avg_minutes'
]

form_cols = [
    'player_last5_scoring_rate', 'player_last10_scoring_rate',
    'player_last5_avg_xG', 'player_last10_avg_xG',
    'player_last5_avg_npxG', 'player_last10_avg_npxG',
    'player_last5_avg_shots', 'player_last10_avg_shots'
]

trend_cols = ['player_xG_trend_last5', 'player_xG_trend_last10']

opponent_cols = ['opponent_conceding_rate', 'opponent_avg_goals_allowed', 'opponent_goal_environment']

relative_cols = ['player_vs_position_scoring_rate', 'player_vs_position_xG_rate', 'player_vs_position_shot_rate']

all_new_cols = season_cols + form_cols + trend_cols + opponent_cols + relative_cols

for c in all_new_cols:
    train[c] = np.nan

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
fold_scores = []
importances = None
oof_preds = np.zeros(len(train))

print('Building OOF features fold-by-fold...')
for fold, (tr_idx, val_idx) in enumerate(skf.split(train, train[TARGET])):
    tr = train.iloc[tr_idx].copy()
    val = train.iloc[val_idx].copy()

    # Season-level aggregates from tr
    season_grp = tr.groupby(['player_id', 'season'])
    p_season_count = season_grp.size().rename('player_season_appearance_count')
    p_season_scoring = season_grp[TARGET].mean().rename('player_season_scoring_rate')
    p_season_xg = season_grp['avg_xG'].mean().rename('player_season_avg_xG')
    p_season_npxg = season_grp['avg_npxG'].mean().rename('player_season_avg_npxG')
    p_season_shots = season_grp['avg_shots'].mean().rename('player_season_avg_shots')
    p_season_minutes = season_grp['minutes_played'].mean().rename('player_season_avg_minutes')

    # Merge season aggs to val
    val = val.merge(p_season_count, how='left', left_on=['player_id', 'season'], right_index=True)
    val = val.merge(p_season_scoring, how='left', left_on=['player_id', 'season'], right_index=True)
    val = val.merge(p_season_xg, how='left', left_on=['player_id', 'season'], right_index=True)
    val = val.merge(p_season_npxg, how='left', left_on=['player_id', 'season'], right_index=True)
    val = val.merge(p_season_shots, how='left', left_on=['player_id', 'season'], right_index=True)
    val = val.merge(p_season_minutes, how='left', left_on=['player_id', 'season'], right_index=True)

    # Form features: compute rolling stats on tr per player
    tr_sorted = tr.sort_values(['player_id', 'date'])
    grp = tr_sorted.groupby('player_id')
    tr_sorted['r5_scoring'] = grp[TARGET].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
    tr_sorted['r10_scoring'] = grp[TARGET].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
    tr_sorted['r5_xg'] = grp['avg_xG'].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
    tr_sorted['r10_xg'] = grp['avg_xG'].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
    tr_sorted['r5_npxg'] = grp['avg_npxG'].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
    tr_sorted['r10_npxg'] = grp['avg_npxG'].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
    tr_sorted['r5_shots'] = grp['avg_shots'].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
    tr_sorted['r10_shots'] = grp['avg_shots'].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)

    # For val rows, get the most recent tr row per player before val.date using merge_asof
    tr_sorted = tr_sorted.sort_values(['player_id', 'date'])
    val = val.sort_values(['player_id', 'date'])
    val = pd.merge_asof(val, tr_sorted[['player_id', 'date', 'r5_scoring', 'r10_scoring', 'r5_xg', 'r10_xg', 'r5_npxg', 'r10_npxg', 'r5_shots', 'r10_shots']],
                        by='player_id', left_on='date', right_on='date', direction='backward')

    # Rename merged rolling columns to match desired names
    val = val.rename(columns={
        'r5_scoring': 'player_last5_scoring_rate', 'r10_scoring': 'player_last10_scoring_rate',
        'r5_xg': 'player_last5_avg_xG', 'r10_xg': 'player_last10_avg_xG',
        'r5_npxg': 'player_last5_avg_npxG', 'r10_npxg': 'player_last10_avg_npxG',
        'r5_shots': 'player_last5_avg_shots', 'r10_shots': 'player_last10_avg_shots'
    })

    # Trend features: compare last5 / career (career computed from tr)
    career_xg = tr.groupby('player_id')['avg_xG'].mean().rename('career_avg_xG')
    val = val.merge(career_xg, how='left', left_on='player_id', right_index=True)
    val['player_xG_trend_last5'] = val['player_last5_avg_xG'] / val['career_avg_xG']
    val['player_xG_trend_last10'] = val['player_last10_avg_xG'] / val['career_avg_xG']

    # Opponent context: determine opponent club id for tr then compute conceded stats from tr
    def opponent_id(df):
        return np.where(df['home_away'] == 'home', df['away_club_id'], df['home_club_id'])

    tr['opponent_club_id'] = opponent_id(tr)
    # conceded goals when team==home -> conceded = away_club_goals; when away -> conceded = home_club_goals
    tr['conceded'] = np.where(tr['home_away'] == 'home', tr['away_club_goals'], tr['home_club_goals'])
    opp_stats = tr.groupby('opponent_club_id').agg(opponent_conceding_rate=( 'conceded', 'mean'),
                                                    opponent_avg_goals_allowed=('conceded', 'mean'))
    # goal environment: average total goals in opponent matches
    tr['total_goals'] = tr['home_club_goals'] + tr['away_club_goals']
    opp_env = tr.groupby('opponent_club_id')['total_goals'].mean().rename('opponent_goal_environment')
    opp_stats = opp_stats.merge(opp_env, left_index=True, right_index=True)

    # For val, compute opponent id and merge opponent stats
    val['opponent_club_id'] = np.where(val['home_away'] == 'home', val['away_club_id'], val['home_club_id'])
    val = val.merge(opp_stats, how='left', left_on='opponent_club_id', right_index=True)

    # Relative strength: player vs position averages computed on tr
    pos_avg = tr.groupby('position').agg(
        pos_scoring_rate=(TARGET, 'mean'), pos_avg_xG=('avg_xG', 'mean'), pos_avg_shots=('avg_shots', 'mean')
    )
    val = val.merge(pos_avg, how='left', left_on='position', right_index=True)
    val['player_vs_position_scoring_rate'] = val['player_season_scoring_rate'] - val['pos_scoring_rate']
    val['player_vs_position_xG_rate'] = val['player_season_avg_xG'] - val['pos_avg_xG']
    val['player_vs_position_shot_rate'] = val['player_season_avg_shots'] - val['pos_avg_shots']

    # Assign created columns back to train
    for c in all_new_cols:
        if c in val.columns:
            train.loc[val.index, c] = val[c].values
        else:
            train.loc[val.index, c] = np.nan

    print(f'Built Phase2 OOF features for fold {fold+1}/{N_SPLITS}')

# Build test features from full train (historical-only)
print('Building test features from full training set...')
full = train.copy()
full = full.sort_values(['player_id', 'date'])

# season aggs
fg = full.groupby(['player_id', 'season'])
test = test.merge(fg.size().rename('player_season_appearance_count'), how='left', left_on=['player_id', 'season'], right_index=True)
test = test.merge(fg[TARGET].mean().rename('player_season_scoring_rate'), how='left', left_on=['player_id', 'season'], right_index=True)
test = test.merge(fg['avg_xG'].mean().rename('player_season_avg_xG'), how='left', left_on=['player_id', 'season'], right_index=True)
test = test.merge(fg['avg_npxG'].mean().rename('player_season_avg_npxG'), how='left', left_on=['player_id', 'season'], right_index=True)
test = test.merge(fg['avg_shots'].mean().rename('player_season_avg_shots'), how='left', left_on=['player_id', 'season'], right_index=True)
test = test.merge(fg['minutes_played'].mean().rename('player_season_avg_minutes'), how='left', left_on=['player_id', 'season'], right_index=True)

# rolling stats on full
grp = full.groupby('player_id')
full['r5_scoring'] = grp[TARGET].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
full['r10_scoring'] = grp[TARGET].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
full['r5_xg'] = grp['avg_xG'].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
full['r10_xg'] = grp['avg_xG'].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
full['r5_npxg'] = grp['avg_npxG'].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
full['r10_npxg'] = grp['avg_npxG'].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
full['r5_shots'] = grp['avg_shots'].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
full['r10_shots'] = grp['avg_shots'].rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)

full = full.sort_values(['player_id', 'date'])
test = test.sort_values(['player_id', 'date'])
test = pd.merge_asof(test, full[['player_id', 'date', 'r5_scoring', 'r10_scoring', 'r5_xg', 'r10_xg', 'r5_npxg', 'r10_npxg', 'r5_shots', 'r10_shots']],
                     by='player_id', left_on='date', right_on='date', direction='backward')
test = test.rename(columns={
    'r5_scoring': 'player_last5_scoring_rate', 'r10_scoring': 'player_last10_scoring_rate',
    'r5_xg': 'player_last5_avg_xG', 'r10_xg': 'player_last10_avg_xG',
    'r5_npxg': 'player_last5_avg_npxG', 'r10_npxg': 'player_last10_avg_npxG',
    'r5_shots': 'player_last5_avg_shots', 'r10_shots': 'player_last10_avg_shots'
})

# career avg
career_xg = full.groupby('player_id')['avg_xG'].mean().rename('career_avg_xG')
test = test.merge(career_xg, how='left', left_on='player_id', right_index=True)
test['player_xG_trend_last5'] = test['player_last5_avg_xG'] / test['career_avg_xG']
test['player_xG_trend_last10'] = test['player_last10_avg_xG'] / test['career_avg_xG']

# opponent stats from full
full['opponent_club_id'] = np.where(full['home_away'] == 'home', full['away_club_id'], full['home_club_id'])
full['conceded'] = np.where(full['home_away'] == 'home', full['away_club_goals'], full['home_club_goals'])
opp_stats = full.groupby('opponent_club_id').agg(opponent_conceding_rate=('conceded', 'mean'), opponent_avg_goals_allowed=('conceded', 'mean'))
full['total_goals'] = full['home_club_goals'] + full['away_club_goals']
opp_env = full.groupby('opponent_club_id')['total_goals'].mean().rename('opponent_goal_environment')
opp_stats = opp_stats.merge(opp_env, left_index=True, right_index=True)
test['opponent_club_id'] = np.where(test['home_away'] == 'home', test['away_club_id'], test['home_club_id'])
test = test.merge(opp_stats, how='left', left_on='opponent_club_id', right_index=True)

# relative strength on full
pos_avg = full.groupby('position').agg(pos_scoring_rate=(TARGET, 'mean'), pos_avg_xG=('avg_xG', 'mean'), pos_avg_shots=('avg_shots', 'mean'))
test = test.merge(pos_avg, how='left', left_on='position', right_index=True)
test['player_vs_position_scoring_rate'] = test['player_season_scoring_rate'] - test['pos_scoring_rate']
test['player_vs_position_xG_rate'] = test['player_season_avg_xG'] - test['pos_avg_xG']
test['player_vs_position_shot_rate'] = test['player_season_avg_shots'] - test['pos_avg_shots']

# Save sample aggregate snapshots
os.makedirs('artifacts/phase2', exist_ok=True)
train[['appearance_id'] + all_new_cols].head(2000).to_csv('artifacts/phase2/train_phase2_sample.csv', index=False)
test[['appearance_id'] + all_new_cols].head(2000).to_csv('artifacts/phase2/test_phase2_sample.csv', index=False)

print('Running quick CatBoost 3-fold CV to validate phase2 features...')
EXCLUDE = ['appearance_id', TARGET]
features = [c for c in train.columns if c not in EXCLUDE]
cat_cols = train[features].select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
X = train[features].copy()
for c in cat_cols:
    X[c] = X[c].astype(str).fillna('__NA__')

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
fold_aps = []
importances_acc = np.zeros(len(features))
oof = np.zeros(len(train))

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, train[TARGET])):
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = train[TARGET].iloc[tr_idx], train[TARGET].iloc[val_idx]

    model = CatBoostClassifier(iterations=MAX_ITERS, learning_rate=0.05, depth=6, eval_metric='PRAUC', random_seed=RANDOM_STATE, early_stopping_rounds=EARLY_STOP, verbose=100)
    model.fit(X_tr, y_tr, eval_set=(X_val, y_val), cat_features=cat_cols, use_best_model=True)

    p_val = model.predict_proba(X_val)[:, 1]
    ap = average_precision_score(y_val, p_val)
    fold_aps.append(ap)
    importances_acc += np.array(model.get_feature_importance(type='FeatureImportance'))
    oof[val_idx] = p_val
    print(f'Fold {fold+1} AP: {ap:.5f}, best_iter={model.get_best_iteration()}')

# Save results and report
pd.DataFrame({'appearance_id': train['appearance_id'], 'oof_pred': oof}).to_csv('artifacts/phase2/phase2_oof.csv', index=False)
fi = pd.DataFrame({'feature': features, 'importance': importances_acc / N_SPLITS}).sort_values('importance', ascending=False)
fi.to_csv('artifacts/phase2/phase2_feature_importances.csv', index=False)

mean_ap = np.mean(fold_aps)
std_ap = np.std(fold_aps)
improvement = mean_ap - BASELINE_CATBOOST_AP

with open('artifacts/phase2_aggregate_report.md', 'w') as f:
    f.write('# Phase 2 Aggregate Report\n\n')
    f.write('## Feature Definitions\n')
    for line in season_cols:
        f.write(f'- `{line}`: season-level historical aggregate for (player_id, season)\n')
    f.write('\n')
    f.write('## Leakage Prevention\n')
    f.write('- All validation fold features were computed using only training-fold rows (Out-of-Fold aggregation).\n')
    f.write('- Test features computed from full training set only (no access to test targets).\n\n')
    f.write('## CV Results\n')
    f.write(f'- Fold APs: { [round(x,5) for x in fold_aps] }\n')
    f.write(f'- Mean AP: {mean_ap:.5f}\n')
    f.write(f'- Std AP: {std_ap:.5f}\n')
    f.write(f'- Improvement vs Phase1 baseline ({BASELINE_CATBOOST_AP}): {improvement:.5f}\n\n')
    f.write('## Top Phase2 Features\n')
    f.write(fi.head(20).to_markdown(index=False))
    f.write('\n\n')
    if improvement >= 0.01:
        f.write('## Recommendation: Strong improvement — continue Phase 3 focusing on temporal features.\n')
    elif improvement >= 0.003:
        f.write('## Recommendation: Moderate improvement — expand form windows and tune.\n')
    else:
        f.write('## Recommendation: Weak or no improvement — deprioritize deep temporal aggregates.\n')

print('Phase2 experiment complete. Report at artifacts/phase2_aggregate_report.md')
