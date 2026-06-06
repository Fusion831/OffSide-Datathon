# CatBoost Baseline Report

Summary from provided training log:

- bestTest (validation PRAUC): 0.4750070104
- bestIteration: 986 (model shrunk to 987 iterations)

Notes:
- The log excerpt corresponds to a single validation run (one fold). Fold-level AP scores were not provided.
- To compute a reliable 3/5-fold mean and ensemble scores we need CatBoost fold predictions or to rerun CatBoost with StratifiedKFold.

If you confirm you want full CatBoost CV recorded here, I can run a 5-fold CatBoost CV and save fold APs and feature importances.
