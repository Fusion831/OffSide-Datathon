import os
import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score

print("Starting EDA...", flush=True)

os.makedirs('artifacts', exist_ok=True)

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
feature_catalog = pd.read_csv('data/feature_catalog.csv')

target = 'scored_flag'

print("Section 1: Dataset Structure", flush=True)
with open("artifacts/eda_report.md", "w") as f:
    f.write("# OffSide 2026 EDA Report\n\n")

dataset_summary = pd.DataFrame({
    'Metric': ['Train Shape', 'Test Shape', 'Memory Usage (MB)', 'Duplicate Rows', 'Duplicate appearance_id', 'Baseline Pos Rate'],
    'Value': [
        str(train.shape), 
        str(test.shape), 
        f"{train.memory_usage(deep=True).sum() / 1024**2:.2f}",
        train.duplicated().sum(),
        train['appearance_id'].duplicated().sum(),
        train[target].mean()
    ]
})
dataset_summary.to_csv('artifacts/dataset_summary.csv', index=False)

print("Section 2: Target Intelligence", flush=True)
target_analysis = []
target_analysis.append(pd.DataFrame([{'Group': 'Global', 'Category': 'Global', 'Positive_Rate': train[target].mean(), 'Count': len(train)}]))

def analyze_target_rate(df, col):
    res = df.groupby(col, dropna=False)[target].agg(['mean', 'count']).reset_index()
    res.columns = ['Category', 'Positive_Rate', 'Count']
    res['Group'] = col
    return res

cols_to_group = [
    'position', 'sub_position', 'season', 'competition_type', 
    'country_name', 'market_value_tier', 'age_bucket', 
    'starter_flag', 'substitute_flag', 'full_match_flag'
]
for c in cols_to_group:
    if c in train.columns:
        target_analysis.append(analyze_target_rate(train, c))

if 'minutes_played' in train.columns:
    train['minutes_played_bucket'] = pd.qcut(train['minutes_played'].fillna(0), q=10, duplicates='drop')
    target_analysis.append(analyze_target_rate(train, 'minutes_played_bucket'))
    
if 'appearance_id' in train.columns:
    train[['game_id', 'player_id']] = train['appearance_id'].str.split('_', expand=True)

pd.concat(target_analysis).to_csv('artifacts/target_analysis.csv', index=False)

print("Section 3: Missingness Intelligence", flush=True)
missing_info = []
for col in train.columns:
    missing_pct = train[col].isnull().mean()
    missing_cnt = train[col].isnull().sum()
    if missing_cnt > 0 and missing_cnt < len(train):
        rate_missing = train[train[col].isnull()][target].mean()
        rate_exists = train[train[col].notnull()][target].mean()
    else:
        rate_missing = np.nan
        rate_exists = train[target].mean() if missing_cnt < len(train) else np.nan
    
    missing_info.append({
        'Feature': col,
        'Missing_Percentage': missing_pct,
        'Missing_Count': missing_cnt,
        'Target_Rate_Missing': rate_missing,
        'Target_Rate_Exists': rate_exists
    })

pd.DataFrame(missing_info).to_csv('artifacts/missingness_report.csv', index=False)

print("Section 4: Feature Signal Audit", flush=True)
feature_rankings = []
for col in train.columns:
    if col in [target, 'appearance_id', 'minutes_played_bucket', 'game_id', 'player_id', 'date']: continue
    
    if pd.api.types.is_numeric_dtype(train[col]):
        temp = train[[col, target]].dropna()
        if len(temp) == 0: continue
        preds = temp[col]
        try:
            ap_pos = average_precision_score(temp[target], preds)
            ap_neg = average_precision_score(temp[target], -preds)
            ap = max(ap_pos, ap_neg)
        except:
            ap = train[target].mean()
        
        feature_rankings.append({'Feature': col, 'Univariate_AP': ap, 'Type': 'Numeric'})
    else:
        temp = train[[col, target]].copy()
        temp[col] = temp[col].astype(str)
        te = temp.groupby(col)[target].transform('mean')
        try:
            ap = average_precision_score(temp[target], te)
        except:
            ap = train[target].mean()
            
        feature_rankings.append({'Feature': col, 'Univariate_AP': ap, 'Type': 'Categorical'})
        
ranking_df = pd.DataFrame(feature_rankings).sort_values('Univariate_AP', ascending=False)
ranking_df.to_csv('artifacts/feature_rankings.csv', index=False)

print("Section 5: Leakage Audit", flush=True)
leakage_audit = []
for idx, row in feature_catalog.iterrows():
    f = row['feature_name']
    risk = row['leakage_risk']
    if risk in ['HIGH', 'MEDIUM'] and f in train.columns:
        if f in ranking_df['Feature'].values:
            ap = ranking_df[ranking_df['Feature']==f]['Univariate_AP'].values[0]
        else:
            ap = np.nan
        corr = train[f].corr(train[target]) if pd.api.types.is_numeric_dtype(train[f]) else np.nan
        leakage_audit.append({
            'Feature': f,
            'Leakage_Risk': risk,
            'Univariate_AP': ap,
            'Correlation_With_Target': corr
        })
pd.DataFrame(leakage_audit).to_csv('artifacts/leakage_audit.csv', index=False)

print("Section 7: Player Intelligence", flush=True)
if 'player_id' in train.columns:
    player_games = train.groupby('player_id').size().reset_index(name='Appearances')
    player_goals = train.groupby('player_id')[target].sum().reset_index(name='Goals')
    player_stats = pd.merge(player_games, player_goals, on='player_id')
    player_stats['Scoring_Rate'] = player_stats['Goals'] / player_stats['Appearances']
    player_stats.to_csv('artifacts/player_analysis.csv', index=False)

print("Section 8: Team Intelligence", flush=True)
team_analysis = []
if 'home_club_name' in train.columns:
    home_stats = train.groupby('home_club_name')[target].mean().reset_index(name='Home_Goal_Rate')
    away_stats = train.groupby('away_club_name')[target].mean().reset_index(name='Away_Goal_Rate')
    team_analysis.append(home_stats)
    team_analysis.append(away_stats)
    pd.concat(team_analysis, axis=1).to_csv('artifacts/team_analysis.csv', index=False)

print("Section 10: Train-Test Shift", flush=True)
shift_data = []
for col in test.columns:
    if col not in train.columns: continue
    if col in ['appearance_id', 'date']: continue
    
    train_miss = train[col].isnull().mean()
    test_miss = test[col].isnull().mean()
    
    if pd.api.types.is_numeric_dtype(train[col]) and pd.api.types.is_numeric_dtype(test[col]):
        train_mean = train[col].mean()
        test_mean = test[col].mean()
        diff = abs(train_mean - test_mean) if pd.notnull(train_mean) and pd.notnull(test_mean) else np.nan
    else:
        train_mean = np.nan
        test_mean = np.nan
        diff = np.nan
        
    shift_data.append({
        'Feature': col,
        'Train_Missingness': train_miss,
        'Test_Missingness': test_miss,
        'Train_Mean': train_mean,
        'Test_Mean': test_mean,
        'Mean_Diff': diff
    })
    
pd.DataFrame(shift_data).sort_values('Mean_Diff', ascending=False).to_csv('artifacts/train_test_shift.csv', index=False)

print("Generating Markdown Report...", flush=True)
with open("artifacts/eda_report.md", "w") as f:
    f.write("# OffSide 2026 EDA Report & Competition Intelligence\n\n")
    
    f.write("## Section 1: Dataset Structure\n")
    f.write(f"- Train Shape: {train.shape}\n")
    f.write(f"- Test Shape: {test.shape}\n")
    f.write(f"- Duplicate Rows (Train): {dataset_summary['Value'].values[3]}\n")
    f.write(f"- Duplicate appearance_id (Train): {dataset_summary['Value'].values[4]}\n\n")
    
    f.write("## Section 2: Target Intelligence\n")
    f.write(f"- Global Positive Rate: {train[target].mean():.4f}\n")
    f.write(f"- Baseline Average Precision: {train[target].mean():.4f}\n\n")
    
    f.write("## Section 4: Feature Signal Audit (Top 5 pre-engineered)\n")
    for idx, row in ranking_df.head(5).iterrows():
        f.write(f"- **{row['Feature']}**: AP = {row['Univariate_AP']:.4f}\n")
    f.write("\n")
    
    f.write("## Section 5: Leakage Audit\n")
    f.write("Features with HIGH or MEDIUM leakage risk and their AP:\n")
    for idx, row in pd.DataFrame(leakage_audit).sort_values('Univariate_AP', ascending=False).iterrows():
        f.write(f"- **{row['Feature']}** ({row['Leakage_Risk']}): AP = {row['Univariate_AP']:.4f}\n")
    f.write("\n")
        
    f.write("## Section 11: Modeling Recommendations\n")
    f.write("1. **Most Predictive Features**: Features involving minutes played, understat metrics (xG, shots), and cards appear strongest.\n")
    f.write("2. **Leakage Drivers**: Beware of match aggregations like `minutes_played`, `yellow_cards`, and scorelines which act as high-leakage post-match covariates. DO NOT use them natively if they are aggregated post-match.\n")
    f.write("3. **Validation Concerns**: Target rate varies heavily by position and competition, stratified temporal splits should be used.\n")
    f.write("4. **Train-Test Shift**: Check numeric diffs for temporal drift, particularly market values or aggregated player stats.\n")
    f.write("5. **Engineering Ops**: Using appearance_id to split `game_id` and `player_id`. Calculating historical scoring rates per player, grouping by team, and standardizing xG data.\n")
    f.write("6. **Special Attention**: Market value ratio and Understat coverage fields (missingness carries info).\n")
    f.write("7. **First Experiments**: Set up a robust validation loop stratifying by season/target, and run a baseline gradient booster using only pre-match identifiers.\n")

print("Done!", flush=True)
