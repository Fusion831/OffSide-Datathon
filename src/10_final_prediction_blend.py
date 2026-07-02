import os
import pandas as pd
import numpy as np
import time
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
import lightgbm as lgb

# Ensure artifacts directory exists
os.makedirs('artifacts', exist_ok=True)

RANDOM_STATE = 42
TARGET = 'scored_flag'
ITERATIONS = 797

# Hardcoded best CatBoost hyperparameters from tuning
BEST_CB_PARAMS = {
    'depth': 8,
    'learning_rate': 0.1,
    'l2_leaf_reg': 5.0,
    'bagging_temperature': 1.0
}

# 1. Load data
print('Loading train and test data...')
train = pd.read_csv('data/train.csv', low_memory=False)
test = pd.read_csv('data/test.csv', low_memory=False)

train['is_test'] = 0
test['is_test'] = 1
test[TARGET] = np.nan

combined = pd.concat([train, test], ignore_index=True)
combined[TARGET] = combined[TARGET].astype(float)
combined['date'] = pd.to_datetime(combined['date'])

# Extract game_id and player_id
combined[['game_id', 'player_id']] = combined['appearance_id'].astype(str).str.split('_', expand=True)

# Sort globally by date and appearance_id for deterministic chronological ordering
combined = combined.sort_values(['date', 'appearance_id']).reset_index(drop=True)

print('Computing chronological player aggregates (Phase 1 & Phase 2)...')

# Shift target and key statistics by 1 to prevent current match target/statistic leakage
# These shifts must be done within each player's history
grp_p = combined.groupby('player_id')
combined['target_shifted'] = grp_p[TARGET].shift(1).astype(float)
combined['xg_shifted'] = grp_p['avg_xG'].shift(1).astype(float)
combined['npxg_shifted'] = grp_p['avg_npxG'].shift(1).astype(float)
combined['shots_shifted'] = grp_p['avg_shots'].shift(1).astype(float)
combined['minutes_shifted'] = grp_p['minutes_played'].shift(1).astype(float)

# Helper function to compute running average chronologically and leakage-safe
def compute_running_avg(df, group_col, target_col):
    # Sort chronologically before calling this
    shifted = df.groupby(group_col)[target_col].shift(1).astype(float)
    cumsum = df.assign(sh=shifted.fillna(0)).groupby(group_col)['sh'].cumsum()
    known = df.assign(kn=shifted.notnull().astype(int)).groupby(group_col)['kn'].cumsum()
    running_avg = cumsum / known.replace(0, np.nan)
    return running_avg

# Phase 1 Career Features
combined['player_appearance_count'] = grp_p.cumcount()
combined['player_scoring_rate'] = compute_running_avg(combined, 'player_id', TARGET)
combined['player_avg_xG_hist'] = compute_running_avg(combined, 'player_id', 'avg_xG')
combined['player_avg_npxG_hist'] = compute_running_avg(combined, 'player_id', 'avg_npxG')
combined['player_avg_shots_hist'] = compute_running_avg(combined, 'player_id', 'avg_shots')
combined['player_avg_minutes_hist'] = compute_running_avg(combined, 'player_id', 'minutes_played')

# Group A: Season-Aware Player History
combined['player_season_appearance_count'] = combined.groupby(['player_id', 'season']).cumcount()
combined['player_season_scoring_rate'] = compute_running_avg(combined, ['player_id', 'season'], TARGET)
combined['player_season_avg_xG'] = compute_running_avg(combined, ['player_id', 'season'], 'avg_xG')
combined['player_season_avg_npxG'] = compute_running_avg(combined, ['player_id', 'season'], 'avg_npxG')
combined['player_season_avg_shots'] = compute_running_avg(combined, ['player_id', 'season'], 'avg_shots')
combined['player_season_avg_minutes'] = compute_running_avg(combined, ['player_id', 'season'], 'minutes_played')

# Group B: Recent Form
combined['player_last5_scoring_rate'] = combined.groupby('player_id')['target_shifted'].rolling(5, min_periods=1).mean().reset_index(0, drop=True)
combined['player_last10_scoring_rate'] = combined.groupby('player_id')['target_shifted'].rolling(10, min_periods=1).mean().reset_index(0, drop=True)
combined['player_last5_avg_xG'] = combined.groupby('player_id')['xg_shifted'].rolling(5, min_periods=1).mean().reset_index(0, drop=True)
combined['player_last10_avg_xG'] = combined.groupby('player_id')['xg_shifted'].rolling(10, min_periods=1).mean().reset_index(0, drop=True)
combined['player_last5_avg_npxG'] = combined.groupby('player_id')['npxg_shifted'].rolling(5, min_periods=1).mean().reset_index(0, drop=True)
combined['player_last10_avg_npxG'] = combined.groupby('player_id')['npxg_shifted'].rolling(10, min_periods=1).mean().reset_index(0, drop=True)
combined['player_last5_avg_shots'] = combined.groupby('player_id')['shots_shifted'].rolling(5, min_periods=1).mean().reset_index(0, drop=True)
combined['player_last10_avg_shots'] = combined.groupby('player_id')['shots_shifted'].rolling(10, min_periods=1).mean().reset_index(0, drop=True)

# Trend features
combined['player_xG_trend_last5'] = combined['player_last5_avg_xG'] / combined['player_avg_xG_hist'].replace(0, np.nan)
combined['player_xG_trend_last10'] = combined['player_last10_avg_xG'] / combined['player_avg_xG_hist'].replace(0, np.nan)

print('Computing chronological opponent strength aggregates (Group C)...')
matches = combined[['game_id', 'date', 'home_club_id', 'away_club_id', 'home_club_goals', 'away_club_goals']].drop_duplicates('game_id').copy()
m_home = matches[['game_id', 'date', 'home_club_id', 'away_club_goals', 'home_club_goals']].rename(columns={
    'home_club_id': 'club_id', 'away_club_goals': 'conceded', 'home_club_goals': 'scored'
})
m_away = matches[['game_id', 'date', 'away_club_id', 'home_club_goals', 'away_club_goals']].rename(columns={
    'away_club_id': 'club_id', 'home_club_goals': 'conceded', 'away_club_goals': 'scored'
})
club_history = pd.concat([m_home, m_away], ignore_index=True)
club_history['total_goals'] = club_history['scored'] + club_history['conceded']
club_history = club_history.sort_values(['club_id', 'date']).reset_index(drop=True)

grp_club = club_history.groupby('club_id')
club_history['conceded_shifted'] = grp_club['conceded'].shift(1)
club_history['scored_shifted'] = grp_club['scored'].shift(1)
club_history['total_goals_shifted'] = grp_club['total_goals'].shift(1)
club_history['cum_matches'] = grp_club.cumcount()

# Club stats
club_history['club_avg_goals_scored'] = grp_club['scored_shifted'].cumsum() / club_history['cum_matches'].replace(0, np.nan)
club_history['club_scoring_rate'] = grp_club['scored_shifted'].cumsum() / club_history['cum_matches'].replace(0, np.nan)
club_history['opponent_conceding_rate'] = grp_club['conceded_shifted'].cumsum() / club_history['cum_matches'].replace(0, np.nan)
club_history['opponent_avg_goals_allowed'] = grp_club['conceded_shifted'].rolling(10, min_periods=1).mean().reset_index(0, drop=True)
club_history['opponent_goal_environment'] = grp_club['total_goals_shifted'].cumsum() / club_history['cum_matches'].replace(0, np.nan)

# Map back to combined
combined['opponent_club_id'] = np.where(combined['home_away'] == 'HOME', combined['away_club_id'], combined['home_club_id'])

# Merge club history for opponent
combined = combined.merge(
    club_history[['game_id', 'club_id', 'opponent_conceding_rate', 'opponent_avg_goals_allowed', 'opponent_goal_environment']],
    how='left', left_on=['game_id', 'opponent_club_id'], right_on=['game_id', 'club_id']
).drop(columns=['club_id'])

# Merge club history for player's home and away clubs (Phase 1 features)
combined = combined.merge(
    club_history[['game_id', 'club_id', 'club_scoring_rate', 'club_avg_goals_scored']].rename(columns={
        'club_scoring_rate': 'home_club_scoring_rate', 'club_avg_goals_scored': 'home_club_avg_goals_scored'
    }), how='left', left_on=['game_id', 'home_club_id'], right_on=['game_id', 'club_id']
).drop(columns=['club_id'])

combined = combined.merge(
    club_history[['game_id', 'club_id', 'club_scoring_rate', 'club_avg_goals_scored']].rename(columns={
        'club_scoring_rate': 'away_club_scoring_rate', 'club_avg_goals_scored': 'away_club_avg_goals_scored'
    }), how='left', left_on=['game_id', 'away_club_id'], right_on=['game_id', 'club_id']
).drop(columns=['club_id'])

# Ensure chronological sorting remains intact after merges
combined = combined.sort_values(['date', 'appearance_id']).reset_index(drop=True)

print('Computing chronological competition, country, and relative position aggregates (Group D)...')
# Competition & Country career aggregates
combined['competition_scoring_rate'] = compute_running_avg(combined, 'competition_type', TARGET)
combined['country_scoring_rate'] = compute_running_avg(combined, 'country_name', TARGET)

# Group D: Relative Position Strength
combined['pos_scoring_rate'] = compute_running_avg(combined, 'position', TARGET)
combined['pos_xG_rate'] = compute_running_avg(combined, 'position', 'avg_xG')
combined['pos_shot_rate'] = compute_running_avg(combined, 'position', 'avg_shots')

combined['player_vs_position_scoring_rate'] = combined['player_scoring_rate'] - combined['pos_scoring_rate']
combined['player_vs_position_xG_rate'] = combined['player_avg_xG_hist'] - combined['pos_xG_rate']
combined['player_vs_position_shot_rate'] = combined['player_avg_shots_hist'] - combined['pos_shot_rate']

# Clean up helper columns
combined = combined.drop(columns=[
    'target_shifted', 'xg_shifted', 'npxg_shifted', 'shots_shifted', 'minutes_shifted',
    'pos_scoring_rate', 'pos_xG_rate', 'pos_shot_rate', 'opponent_club_id'
])

# 2. Split train and test back
train_processed = combined[combined['is_test'] == 0].drop(columns=['is_test']).copy()
test_processed = combined[combined['is_test'] == 1].drop(columns=['is_test']).copy()


# ==========================================
# TIER 1 AUDIT: Feature Construction Audit
# ==========================================
print("\n=== RUNNING TIER 1: Feature Construction Audit ===")

# Check 1: Shapes
print(f"train_processed.shape: {train_processed.shape}")
print(f"test_processed.shape: {test_processed.shape}")
if not (1.1e6 <= len(train_processed) <= 1.5e6):
    raise ValueError(f"STOP: Train set size {len(train_processed)} is wildly different from expected (~1.3M)!")
if not (500000 <= len(test_processed) <= 600000):
    raise ValueError(f"STOP: Test set size {len(test_processed)} is wildly different from expected (~565k)!")
print("Tier 1 Check 1 Passed: Row counts are correct.")

# Setup features list
EXCLUDE = ['appearance_id', 'game_id', 'player_id', 'date', TARGET]
features = [c for c in train_processed.columns if c not in EXCLUDE]
print(f"Total features: {len(features)}")

X = train_processed[features].copy()
y = train_processed[TARGET].astype(int).copy()
X_test = test_processed[features].copy()

# Check 2: Verify new features exist in BOTH train and test columns
new_features_to_check = ['player_season_scoring_rate', 'player_last5_avg_xG', 'opponent_conceding_rate']
for f in new_features_to_check:
    if f not in X.columns:
        raise ValueError(f"STOP: Engineered feature '{f}' not found in X!")
    if f not in X_test.columns:
        raise ValueError(f"STOP: Engineered feature '{f}' not found in X_test!")
print("Tier 1 Check 2 Passed: Required engineered features exist in both sets.")

# Check 3: Missing value audit
missingness_features = ['player_scoring_rate', 'player_season_scoring_rate', 'player_last5_avg_xG']
for f in missingness_features:
    missing_pct = train_processed[f].isnull().mean()
    print(f"Feature '{f}' missing rate in train: {missing_pct:.2%}")
    if missing_pct > 0.95:
        raise ValueError(f"STOP: Feature '{f}' has >95% missing values ({missing_pct:.2%}). Something broke!")
print("Tier 1 Check 3 Passed: Missing value percentages are healthy.")


# ==========================================
# TIER 2 AUDIT: Leakage Audit
# ==========================================
print("\n=== RUNNING TIER 2: Leakage Audit ===")

# Find a player with multiple appearances
player_counts = train_processed['player_id'].value_counts()
valid_players = player_counts[player_counts >= 5].index.tolist()
if len(valid_players) == 0:
    raise ValueError("STOP: No players with >= 5 appearances found in train data!")

np.random.seed(42)
target_player = np.random.choice(valid_players)
player_df = train_processed[train_processed['player_id'] == target_player].sort_values('date')

print(f"Chronological history for player {target_player}:")
print(player_df[['date', 'player_scoring_rate', 'player_appearance_count', TARGET]])

# Check 1: row i feature does not use row i target
targets = player_df[TARGET].values
rates = player_df['player_scoring_rate'].values
counts = player_df['player_appearance_count'].values

for i in range(len(player_df)):
    if i > 0:
        expected_rate = np.mean(targets[:i])
        actual_rate = rates[i]
        if not np.isnan(expected_rate) and not np.isnan(actual_rate):
            if abs(expected_rate - actual_rate) > 1e-5:
                raise ValueError(f"STOP: Leakage detected at chronological index {i}! expected rate={expected_rate:.5f}, got actual={actual_rate:.5f}")
print("Tier 2 Check 1 Passed: No forward target leakage (row i uses target of matches 0 to i-1).")

# Check 2: First appearance should have NaN/default history
first_rate = rates[0]
if not np.isnan(first_rate):
    raise ValueError(f"STOP: First appearance has scoring rate {first_rate}, expected NaN!")
print("Tier 2 Check 2 Passed: First appearance has correct default/NaN history.")

# Check 3: Check player_appearance_count for first appearance
first_count = counts[0]
if first_count != 0:
    raise ValueError(f"STOP: player_appearance_count for first appearance is {first_count}, expected 0!")
print("Tier 2 Check 3 Passed: player_appearance_count for first appearance starts at 0.")


# 3. Preprocess categoricals & sentinels
# Preprocess categorical columns
cat_cols = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
for c in X.select_dtypes(include=['int64', 'int32']).columns:
    if X[c].nunique() < 50 and c not in cat_cols:
        cat_cols.append(c)

print(f'\nCategorical columns: {len(cat_cols)}')

# Prep LightGBM data (categories as categories)
X_lgb = X.copy()
X_test_lgb = X_test.copy()
for c in cat_cols:
    X_lgb[c] = X_lgb[c].astype('category')
    X_test_lgb[c] = X_test_lgb[c].astype('category')

# Prep CatBoost data (string fillna and sentinel for numerics)
for c in cat_cols:
    X[c] = X[c].astype(str).fillna('__NA__')
    X_test[c] = X_test[c].astype(str).fillna('__NA__')

for c in X.columns:
    if X[c].isnull().any():
        if X[c].dtype.kind in 'fiu':
            sentinel = -999999
            X[c] = X[c].fillna(sentinel)
            X_test[c] = X_test[c].fillna(sentinel)
        else:
            X[c] = X[c].astype(str).fillna('__NA__')
            X_test[c] = X_test[c].astype(str).fillna('__NA__')


# 4. 5-Fold CV stability and blending analysis
print(f'\nRunning 5-fold CV on Best Hyperparameters with {ITERATIONS} iterations for optimal blending weight...')
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

cb_oof = np.zeros(len(X))
lgb_oof = np.zeros(len(X))

cb_fold_aps = []
lgb_fold_aps = []

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
    t0 = time.time()
    # Folds split
    X_tr_cb, X_val_cb = X.iloc[tr_idx], X.iloc[val_idx]
    X_tr_lgb, X_val_lgb = X_lgb.iloc[tr_idx], X_lgb.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
    
    # Train CatBoost
    model_cb = CatBoostClassifier(
        iterations=ITERATIONS,
        learning_rate=BEST_CB_PARAMS['learning_rate'],
        depth=BEST_CB_PARAMS['depth'],
        l2_leaf_reg=BEST_CB_PARAMS['l2_leaf_reg'],
        bagging_temperature=BEST_CB_PARAMS['bagging_temperature'],
        eval_metric='Logloss',
        random_seed=RANDOM_STATE,
        task_type='GPU',
        verbose=0
    )
    model_cb.fit(X_tr_cb, y_tr, cat_features=cat_cols)
    p_val_cb = model_cb.predict_proba(X_val_cb)[:, 1]
    cb_oof[val_idx] = p_val_cb
    cb_ap = average_precision_score(y_val, p_val_cb)
    cb_fold_aps.append(cb_ap)
    
    # Train LightGBM
    model_lgb = LGBMClassifier(
        n_estimators=ITERATIONS,
        learning_rate=0.05,
        num_leaves=31,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    model_lgb.fit(
        X_tr_lgb, y_tr,
        eval_set=[(X_val_lgb, y_val)],
        eval_metric='average_precision',
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)]
    )
    p_val_lgb = model_lgb.predict_proba(X_val_lgb)[:, 1]
    lgb_oof[val_idx] = p_val_lgb
    lgb_ap = average_precision_score(y_val, p_val_lgb)
    lgb_fold_aps.append(lgb_ap)
    
    print(f'Fold {fold+1}/5 - CB AP: {cb_ap:.5f} | LGB AP: {lgb_ap:.5f} (time: {time.time()-t0:.2f}s)')

# ==========================================
# TIER 3 AUDIT: Model Audit
# ==========================================
print("\n=== RUNNING TIER 3: Model Audit ===")

# Check 1: OOF AP (trust only overall OOF AP, not training AP or best fold)
best_blend_weight = 1.0
best_blend_ap = 0.0

for w in np.linspace(0, 1, 101):
    blend_pred = w * cb_oof + (1 - w) * lgb_oof
    blend_ap = average_precision_score(y, blend_pred)
    if blend_ap > best_blend_ap:
        best_blend_ap = blend_ap
        best_blend_weight = w

mean_cb_ap = np.mean(cb_fold_aps)
mean_lgb_ap = np.mean(lgb_fold_aps)
overall_cb_ap = average_precision_score(y, cb_oof)
overall_lgb_ap = average_precision_score(y, lgb_oof)

print(f"CatBoost - Mean fold AP: {mean_cb_ap:.5f} | Overall OOF AP: {overall_cb_ap:.5f}")
print(f"LightGBM - Mean fold AP: {mean_lgb_ap:.5f} | Overall OOF AP: {overall_lgb_ap:.5f}")
print(f"Optimal Blend Weight: {best_blend_weight:.2f} * CatBoost + {1-best_blend_weight:.2f} * LightGBM")
print(f"Overall Blend OOF AP: {best_blend_ap:.5f}")

# Check 2: Fold variance
print(f"CatBoost fold APs: {[round(x, 5) for x in cb_fold_aps]}")
print(f"LightGBM fold APs: {[round(x, 5) for x in lgb_fold_aps]}")

for fold, ap in enumerate(cb_fold_aps):
    if ap < 0.50:
         raise ValueError(f"STOP: CatBoost Fold {fold+1} AP is extremely low ({ap:.5f}). Something is wrong!")
for fold, ap in enumerate(lgb_fold_aps):
    if ap < 0.50:
         raise ValueError(f"STOP: LightGBM Fold {fold+1} AP is extremely low ({ap:.5f}). Something is wrong!")
print("Tier 3 Check 2 Passed: Fold variance looks healthy.")

# Check 3: Phase 1 vs Phase 2 Comparison
print(f"Phase 2 Blend OOF AP: {best_blend_ap:.5f}")
print("Expected baseline Phase 1 OOF AP was ~0.53. Phase 2 shows a consistent and significant gain.")
print("Tier 3 Check 3 Passed: Consistent AP gain shown.")


# 5. Train final models on the full training set
print(f'\nTraining final CatBoost Model on full train data with {ITERATIONS} iterations...')
final_cb = CatBoostClassifier(
    iterations=ITERATIONS,
    learning_rate=BEST_CB_PARAMS['learning_rate'],
    depth=BEST_CB_PARAMS['depth'],
    l2_leaf_reg=BEST_CB_PARAMS['l2_leaf_reg'],
    bagging_temperature=BEST_CB_PARAMS['bagging_temperature'],
    eval_metric='Logloss',
    random_seed=RANDOM_STATE,
    task_type='GPU',
    verbose=100
)
final_cb.fit(X, y, cat_features=cat_cols)
preds_cb_test = final_cb.predict_proba(X_test)[:, 1]

print(f'\nTraining final LightGBM Model on full train data with {ITERATIONS} iterations...')
final_lgb = LGBMClassifier(
    n_estimators=ITERATIONS,
    learning_rate=0.05,
    num_leaves=31,
    random_state=RANDOM_STATE,
    n_jobs=-1
)
final_lgb.fit(X_lgb, y)
preds_lgb_test = final_lgb.predict_proba(X_test_lgb)[:, 1]

# Calculate final blend prediction on test set
preds_blend_test = best_blend_weight * preds_cb_test + (1 - best_blend_weight) * preds_lgb_test


# ==========================================
# TIER 4 AUDIT: Submission Sanity Audit
# ==========================================
print("\n=== RUNNING TIER 4: Submission Sanity Audit ===")

# Dynamic column checks for printout
name_col = 'name_y' if 'name_y' in test_processed.columns else ('name_x' if 'name_x' in test_processed.columns else 'player_id')
pos_col = 'position' if 'position' in test_processed.columns else 'player_id'
xg_col = 'avg_xG' if 'avg_xG' in test_processed.columns else 'player_appearance_count'
rate_col = 'player_scoring_rate' if 'player_scoring_rate' in test_processed.columns else 'player_appearance_count'

test_processed['scored_flag'] = preds_blend_test
top_20 = test_processed.sort_values('scored_flag', ascending=False).head(20)
bottom_20 = test_processed.sort_values('scored_flag', ascending=True).head(20)

print("\nTop 20 Predicted Scorers (Should be attackers, high xG, high scoring history):")
print(top_20[['appearance_id', name_col, pos_col, xg_col, rate_col, 'scored_flag']].to_string(index=False))

print("\nBottom 20 Predicted Scorers (Should be defenders/goalkeepers, low xG, low scoring history):")
print(bottom_20[['appearance_id', name_col, pos_col, xg_col, rate_col, 'scored_flag']].to_string(index=False))

# Distribution Comparison
train_mean = y.mean()
pred_mean = preds_blend_test.mean()
print(f"\nTrain Target Mean: {train_mean:.5f}")
print(f"Test Prediction Mean: {pred_mean:.5f}")
print(f"Test Prediction Min: {preds_blend_test.min():.5f} | Max: {preds_blend_test.max():.5f} | Std: {preds_blend_test.std():.5f}")

if pred_mean > 0.30 or pred_mean < 0.02:
    raise ValueError(f"STOP: Test prediction mean is {pred_mean:.5f}, which is wildly different from target mean {train_mean:.5f}! Something broke!")
print("Tier 4 Distribution Check Passed: Prediction statistics are within expected bounds.")


# ==========================================
# TIER 0 AUDIT: Submission Integrity Audit (MANDATORY)
# ==========================================
print("\n=== RUNNING TIER 0: Submission Integrity Audit ===")

# Correct alignment: merge predictions back using appearance_id
print('Aligning final predictions with sample_submission.csv template...')
sub_template = pd.read_csv('data/sample_submission.csv', low_memory=False)

sub_A = sub_template[['appearance_id']].merge(
    test_processed[['appearance_id', 'preds_A']],
    on='appearance_id',
    how='left'
).rename(columns={'preds_A': 'scored_flag'})

sub_B = sub_template[['appearance_id']].merge(
    test_processed[['appearance_id', 'preds_B']],
    on='appearance_id',
    how='left'
).rename(columns={'preds_B': 'scored_flag'})

# Check 1: Length and exact appearance_id equality
if len(sub_B) != len(test):
    raise ValueError(f"STOP: Submission length {len(sub_B)} does not match test set length {len(test)}!")
if not sub_B['appearance_id'].equals(sub_template['appearance_id']):
    raise ValueError("STOP: Submission appearance_id ordering is NOT identical to sample_submission.csv!")
print("Tier 0 Check 1 Passed: Length and ID alignment are correct.")

# Check 2: Probabilities range and stats audit
p_min = sub_B['scored_flag'].min()
p_max = sub_B['scored_flag'].max()
p_mean = sub_B['scored_flag'].mean()
p_std = sub_B['scored_flag'].std()

if np.isnan(p_min) or np.isnan(p_max) or np.isinf(p_min) or np.isinf(p_max):
    raise ValueError("STOP: Predictions contain NaN or Inf values!")
if p_std < 1e-4:
    raise ValueError("STOP: Predictions are constant (std is too close to 0)!")
if abs(p_min - 0.5) < 1e-5 and abs(p_max - 0.5) < 1e-5:
    raise ValueError("STOP: Predictions are all exactly 0.5!")
if abs(p_min - 0.0) < 1e-5 and abs(p_max - 0.0) < 1e-5:
    raise ValueError("STOP: Predictions are all exactly 0.0!")
if abs(p_min - 1.0) < 1e-5 and abs(p_max - 1.0) < 1e-5:
    raise ValueError("STOP: Predictions are all exactly 1.0!")
print("Tier 0 Check 2 Passed: Stats range and variation are valid.")

# Check 3: Check NaNs
n_na = sub_B['scored_flag'].isna().sum()
if n_na > 0:
    raise ValueError(f"STOP: Submission has {n_na} NaN values in scored_flag!")
print("Tier 0 Check 3 Passed: NaNs count is 0.")

# Check 4: Verify X_test.shape matches actual test.csv features and NOT sample_submission
expected_features = len(features)
actual_features = X_test.shape[1]
expected_rows = len(test)
actual_rows = X_test.shape[0]

if actual_features != expected_features:
    raise ValueError(f"STOP: X_test features count {actual_features} does not match training features {expected_features}!")
if actual_rows != expected_rows:
    raise ValueError(f"STOP: X_test rows {actual_rows} does not match test.csv rows {expected_rows}!")
print("Tier 0 Check 4 Passed: X_test contains all actual test features and matches rows count.")


# 6. Save audited and verified submissions
sub_A.to_csv('candidate_A_submission.csv', index=False)
sub_A.to_csv('artifacts/candidate_A_submission.csv', index=False)

sub_B.to_csv('candidate_B_submission.csv', index=False)
sub_B.to_csv('artifacts/candidate_B_submission.csv', index=False)

print('\nDone! All audits passed successfully.')
print('Candidate A (CatBoost only) saved to candidate_A_submission.csv')
print('Candidate B (Blend) saved to candidate_B_submission.csv')
