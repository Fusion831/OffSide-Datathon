import os
import pandas as pd
import numpy as np

os.makedirs('artifacts', exist_ok=True)

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

# Section 1: Identifier Reverse Engineering
id_report_lines = []
id_report_lines.append('# Identifier Analysis')

# appearance_id format
id_sample = train['appearance_id'].astype(str).sample(min(50, len(train)), random_state=0).tolist()
parts = train['appearance_id'].astype(str).str.split('_')
part_counts = parts.map(len).value_counts().to_dict()
id_report_lines.append(f"Appearance ID part counts (by underscore): {part_counts}")

# If two parts, check numeric
if 2 in part_counts:
    split = train['appearance_id'].astype(str).str.split('_', expand=True)
    p0_isnum = pd.to_numeric(split[0], errors='coerce').notnull().mean()
    p1_isnum = pd.to_numeric(split[1], errors='coerce').notnull().mean()
    id_report_lines.append(f"Part0 numeric fraction: {p0_isnum:.4f}")
    id_report_lines.append(f"Part1 numeric fraction: {p1_isnum:.4f}")
    # check uniqueness
    id_report_lines.append(f"Unique part0 values: {split[0].nunique()}\nUnique part1 values: {split[1].nunique()}")
    # test whether part0 aligns with players by checking repeats
    part0_counts = split[0].value_counts()
    id_report_lines.append(f"Part0 top frequencies (sample 5): {part0_counts.head(5).to_dict()}")
    # attempt to infer which is player vs game by checking frequency: players repeat more
    avg_freq_p0 = part0_counts.mean()
    avg_freq_p1 = split[1].value_counts().mean()
    id_report_lines.append(f"Avg frequency part0: {avg_freq_p0:.4f}, part1: {avg_freq_p1:.4f}")
    if avg_freq_p0 > avg_freq_p1:
        id_report_lines.append("Inference: part0 likely `player_id`, part1 likely `game_id` (players repeat across games).")
    else:
        id_report_lines.append("Inference: part1 likely `player_id`, part0 likely `game_id`.")
    # create player_id and game_id
    split_cols = split.copy()
    # choose mapping based on avg_freq
    if avg_freq_p0 > avg_freq_p1:
        train['player_id_inferred'] = split_cols[0]
        train['game_id_inferred'] = split_cols[1]
        test_split = test['appearance_id'].astype(str).str.split('_', expand=True)
        test['player_id_inferred'] = test_split[0]
        test['game_id_inferred'] = test_split[1]
    else:
        train['player_id_inferred'] = split_cols[1]
        train['game_id_inferred'] = split_cols[0]
        test_split = test['appearance_id'].astype(str).str.split('_', expand=True)
        test['player_id_inferred'] = test_split[1]
        test['game_id_inferred'] = test_split[0]
else:
    id_report_lines.append('Unexpected appearance_id format; cannot reliably split into two parts for all rows.')

# Season encoded in appearance_id?
# Check if any part matches season values
seasons = train['season'].astype(str).unique()
season_in_part0 = False
season_in_part1 = False
if 'player_id_inferred' in train.columns:
    season_in_part0 = train['player_id_inferred'].isin(seasons).mean()
    season_in_part1 = train['game_id_inferred'].isin(seasons).mean()
    id_report_lines.append(f"Fraction of inferred player/game ids equal to season values: player_id={season_in_part0:.6f}, game_id={season_in_part1:.6f}")

# Write identifier report
with open('artifacts/identifier_analysis.md', 'w') as f:
    f.write('\n'.join(id_report_lines))

# Section 2: Player Repetition Analysis
if 'player_id_inferred' in train.columns:
    player_counts = train['player_id_inferred'].value_counts().rename_axis('player_id').reset_index(name='appearances')
    player_counts.to_csv('artifacts/player_repetition.csv', index=False)
    # summary
    summary = {}
    summary['unique_players_train'] = player_counts.shape[0]
    summary['median_appearances'] = player_counts['appearances'].median()
    summary['mean_appearances'] = player_counts['appearances'].mean()
    summary['q25'] = player_counts['appearances'].quantile(0.25)
    summary['q75'] = player_counts['appearances'].quantile(0.75)
    # top percent thresholds
    for p in [0.99, 0.95, 0.90]:
        cutoff = player_counts['appearances'].quantile(p)
        pct_players = (player_counts['appearances'] >= cutoff).mean()
        summary[f'top_{int((1-p)*100)}pct_cutoff'] = cutoff
        summary[f'top_{int((1-p)*100)}pct_fraction'] = pct_players
    # write a small csv summary
    pd.DataFrame([summary]).to_csv('artifacts/player_repetition_summary.csv', index=False)
else:
    pd.DataFrame().to_csv('artifacts/player_repetition.csv')

# Section 3: Train-Test Player Overlap
if 'player_id_inferred' in train.columns:
    train_players = set(train['player_id_inferred'].unique())
    test_players = set(test['player_id_inferred'].unique())
    only_train = train_players - test_players
    only_test = test_players - train_players
    both = train_players & test_players
    overlap_stats = {
        'unique_players_train': len(train_players),
        'unique_players_test': len(test_players),
        'only_train': len(only_train),
        'only_test': len(only_test),
        'both': len(both),
        'pct_test_players_in_train': len(both) / max(1, len(test_players)),
        'pct_train_players_in_test': len(both) / max(1, len(train_players))
    }
    pd.DataFrame([overlap_stats]).to_csv('artifacts/player_overlap.csv', index=False)
else:
    pd.DataFrame().to_csv('artifacts/player_overlap.csv')

# Section 4: Team Repetition Analysis
# Use club ids and names
train_home = train['home_club_id'].astype(str).fillna('')
train_away = train['away_club_id'].astype(str).fillna('')
train_clubs = set(train_home.unique()) | set(train_away.unique())
test_home = test['home_club_id'].astype(str).fillna('')
test_away = test['away_club_id'].astype(str).fillna('')
test_clubs = set(test_home.unique()) | set(test_away.unique())

both_clubs = train_clubs & test_clubs
club_stats = {
    'unique_clubs_train': len(train_clubs),
    'unique_clubs_test': len(test_clubs),
    'clubs_in_both': len(both_clubs),
    'pct_test_clubs_in_train': len(both_clubs) / max(1, len(test_clubs))
}
pd.DataFrame([club_stats]).to_csv('artifacts/team_overlap.csv', index=False)

# Section 5: Competition Repetition Analysis
comp_fields = ['competition_type', 'country_name', 'confederation']
comp_rows = []
for c in comp_fields:
    train_cats = set(train[c].dropna().astype(str).unique())
    test_cats = set(test[c].dropna().astype(str).unique())
    both_cats = train_cats & test_cats
    comp_rows.append({
        'field': c,
        'unique_train': len(train_cats),
        'unique_test': len(test_cats),
        'both': len(both_cats),
        'pct_test_in_train': len(both_cats) / max(1, len(test_cats))
    })
pd.DataFrame(comp_rows).to_csv('artifacts/competition_overlap.csv', index=False)

# Section 6: Historical Feature Feasibility
report_lines = []
report_lines.append('# Historical Feature Feasibility')
# Load metrics computed above
pr = pd.read_csv('artifacts/player_repetition_summary.csv') if os.path.exists('artifacts/player_repetition_summary.csv') else None
ov = pd.read_csv('artifacts/player_overlap.csv') if os.path.exists('artifacts/player_overlap.csv') else None
club = pd.read_csv('artifacts/team_overlap.csv') if os.path.exists('artifacts/team_overlap.csv') else None
comp = pd.read_csv('artifacts/competition_overlap.csv') if os.path.exists('artifacts/competition_overlap.csv') else None

# Evaluate player feature potential
player_potential = 'LOW'
just = []
if pr is not None and ov is not None:
    median_apps = pr.loc[0,'median_appearances']
    pct_test_in_train = ov.loc[0,'pct_test_players_in_train']
    just.append(f"median appearances per player = {median_apps}")
    just.append(f"pct of test players seen in train = {pct_test_in_train:.3f}")
    if median_apps >= 3 and pct_test_in_train >= 0.5:
        player_potential = 'HIGH'
    elif median_apps >= 2 and pct_test_in_train >= 0.2:
        player_potential = 'MEDIUM'
    else:
        player_potential = 'LOW'
else:
    just.append('Insufficient player id inference to evaluate.')

report_lines.append('## Player Features')
report_lines.append(f'- Potential: {player_potential}')
for j in just:
    report_lines.append(f'- {j}')

# Team potential
team_potential = 'LOW'
if club is not None:
    pct = club.loc[0,'pct_test_clubs_in_train']
    report_lines.append('\n## Team Features')
    report_lines.append(f'- pct_test_clubs_in_train = {pct:.3f}')
    if pct >= 0.8:
        team_potential = 'HIGH'
    elif pct >= 0.5:
        team_potential = 'MEDIUM'
    else:
        team_potential = 'LOW'
    report_lines.append(f'- Potential: {team_potential}')

# Competition potential
report_lines.append('\n## Competition Features')
comp_pot = {}
for idx, row in comp.iterrows():
    pct = row['pct_test_in_train']
    if pct >= 0.9:
        pot = 'HIGH'
    elif pct >= 0.5:
        pot = 'MEDIUM'
    else:
        pot = 'LOW'
    report_lines.append(f"- Field `{row['field']}`: pct_test_in_train={pct:.3f} -> {pot}")
    comp_pot[row['field']] = pot

# Recommendations for first features
report_lines.append('\n## Recommendations')
rec = []
if player_potential in ['HIGH','MEDIUM']:
    rec.append('- Build player historical aggregates: scoring rate, rolling scoring (last N appearances), historical xG averages, appearance counts.')
else:
    rec.append('- Player historical aggregates likely limited; consider lightweight features (recent appearances, is_repeat_in_test).')

if team_potential in ['HIGH','MEDIUM']:
    rec.append('- Build team-level aggregates: team scoring rate, home/away attacking strength, opponent-adjusted scoring environment.')
else:
    rec.append('- Team aggregates may be less stable; focus on competition-level adjustments.')

# Competition recommendations
if comp_pot.get('competition_type','LOW') in ['HIGH','MEDIUM']:
    rec.append('- Competition-level rates and country-level scoring environment are useful and stable.')

report_lines.extend(rec)

with open('artifacts/historical_signal_report.md', 'w') as f:
    f.write('\n'.join(report_lines))

print('Identity & historical signal artifacts written to artifacts/ (identifier_analysis.md, player_repetition.csv, player_repetition_summary.csv, player_overlap.csv, team_overlap.csv, competition_overlap.csv, historical_signal_report.md)')
