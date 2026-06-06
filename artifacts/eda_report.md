# OffSide 2026 EDA Report & Competition Intelligence

## Section 1: Dataset Structure
- Train Shape: (1319813, 67)
- Test Shape: (565635, 63)
- Duplicate Rows (Train): 0
- Duplicate appearance_id (Train): 0

## Section 2: Target Intelligence
- Global Positive Rate: 0.0854
- Baseline Average Precision: 0.0854

## Section 4: Feature Signal Audit (Top 5 pre-engineered)
- **avg_xG**: AP = 0.2290
- **avg_npxG**: AP = 0.2274
- **avg_shots**: AP = 0.2114
- **avg_xGChain**: AP = 0.1731
- **goal_per_cap**: AP = 0.1674

## Section 5: Leakage Audit
Features with HIGH or MEDIUM leakage risk and their AP:
- **is_attacker** (MEDIUM): AP = 0.1352
- **highest_market_value_in_eur** (MEDIUM): AP = 0.1279
- **log_market_value** (MEDIUM): AP = 0.1234
- **market_value_before_match** (MEDIUM): AP = 0.1234
- **finisher_flag** (MEDIUM): AP = 0.1122
- **is_defender** (MEDIUM): AP = 0.1063
- **creative_player_flag** (MEDIUM): AP = 0.1014
- **starter_flag** (MEDIUM): AP = 0.0973
- **substitute_flag** (MEDIUM): AP = 0.0973
- **market_value_ratio** (MEDIUM): AP = 0.0937
- **minutes_played** (HIGH): AP = 0.0919
- **is_goalkeeper** (MEDIUM): AP = 0.0918
- **value_pct_of_peak** (MEDIUM): AP = 0.0880
- **is_midfielder** (MEDIUM): AP = 0.0879
- **full_match_flag** (MEDIUM): AP = 0.0875
- **veteran_flag** (MEDIUM): AP = 0.0858
- **yellow_cards** (HIGH): AP = 0.0858
- **card_flag** (MEDIUM): AP = 0.0857
- **red_cards** (HIGH): AP = 0.0855
- **prime_age_flag** (MEDIUM): AP = 0.0855
- **market_value_tier** (MEDIUM): AP = 0.0854
- **analytics_coverage_flag** (MEDIUM): AP = 0.0854
- **appearance_id** (HIGH): AP = nan
- **game_id** (HIGH): AP = nan
- **player_id** (HIGH): AP = nan
- **scored_flag** (MEDIUM): AP = nan

## Section 11: Modeling Recommendations
1. **Most Predictive Features**: Features involving minutes played, understat metrics (xG, shots), and cards appear strongest.
2. **Leakage Drivers**: Beware of match aggregations like `minutes_played`, `yellow_cards`, and scorelines which act as high-leakage post-match covariates. DO NOT use them natively if they are aggregated post-match.
3. **Validation Concerns**: Target rate varies heavily by position and competition, stratified temporal splits should be used.
4. **Train-Test Shift**: Check numeric diffs for temporal drift, particularly market values or aggregated player stats.
5. **Engineering Ops**: Using appearance_id to split `game_id` and `player_id`. Calculating historical scoring rates per player, grouping by team, and standardizing xG data.
6. **Special Attention**: Market value ratio and Understat coverage fields (missingness carries info).
7. **First Experiments**: Set up a robust validation loop stratifying by season/target, and run a baseline gradient booster using only pre-match identifiers.
