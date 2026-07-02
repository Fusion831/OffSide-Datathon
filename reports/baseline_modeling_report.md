# Baseline Modeling Report
Note: CatBoost was skipped in this run to avoid rerunning an already-computed model.
LightGBM 5-fold mean AP: 0.41270 (std 0.00183)
LightGBM 3-fold mean AP: 0.41005 (std 0.00185)

CatBoost (single-run log provided): best validation PRAUC = 0.475007 at iteration 986 (single-fold run).

Comparison note:
- The CatBoost single-run PRAUC (0.4750) is substantially higher than the LightGBM 5-fold mean (0.4127). This suggests CatBoost captures stronger signal with these raw features.
- However, the CatBoost value above is from a single validation run; reliable comparisons require fold-level CV for CatBoost (recommended 5-fold stratified to match LightGBM).

Ensembling:
- Cannot compute CatBoost+LightGBM ensemble AP without CatBoost fold predictions. To produce an ensemble AP, either provide CatBoost CV outputs or allow me to run CatBoost CV here.

Recommendation: Use LightGBM 5-fold for stability and run a 5-fold CatBoost CV next (or provide CatBoost CV artifacts) to compute an honest ensemble and finalize the baseline benchmark.
