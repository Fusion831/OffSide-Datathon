# Historical Feature Feasibility
## Player Features
- Potential: HIGH
- median appearances per player = 22.0
- pct of test players seen in train = 0.966

## Team Features
- pct_test_clubs_in_train = 0.970
- Potential: HIGH

## Competition Features
- Field `competition_type`: pct_test_in_train=1.000 -> HIGH
- Field `country_name`: pct_test_in_train=1.000 -> HIGH
- Field `confederation`: pct_test_in_train=1.000 -> HIGH

## Recommendations
- Build player historical aggregates: scoring rate, rolling scoring (last N appearances), historical xG averages, appearance counts.
- Build team-level aggregates: team scoring rate, home/away attacking strength, opponent-adjusted scoring environment.
- Competition-level rates and country-level scoring environment are useful and stable.