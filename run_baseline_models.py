import os
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score

os.makedirs('artifacts', exist_ok=True)

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

TARGET = 'scored_flag'
EXCLUDE = ['appearance_id', TARGET]
SKIP_CATBOOST = True  # do not rerun CatBoost; run LightGBM only

# Prepare features
features = [c for c in train.columns if c not in EXCLUDE]
X = train[features].copy()
y = train[TARGET].copy()

# Identify categorical columns (object and low-cardinality integers)
cat_cols = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
for c in X.select_dtypes(include=['int64', 'int32']).columns:
    if X[c].nunique() < 30 and c not in cat_cols:
        cat_cols.append(c)

# Coerce numeric-like object columns
for c in X.columns:
    if X[c].dtype == 'object':
        coerced = pd.to_numeric(X[c], errors='coerce')
        if coerced.notnull().sum() / len(coerced) > 0.95:
            X[c] = coerced
        else:
            X[c] = X[c].astype('category')

# Prepare LightGBM dataframe: convert categorical columns to pandas 'category'
X_lgb = X.copy()
for c in cat_cols:
    if c in X_lgb.columns:
        X_lgb[c] = X_lgb[c].astype('category')

# We'll run only LightGBM here to avoid rerunning CatBoost
import lightgbm as lgb
from lightgbm import LGBMClassifier

def run_lgb_experiment(n_splits=5, random_state=42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    lgbfold_scores = []
    lgb_imp_accum = np.zeros(len(X_lgb.columns))

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_lgb, y)):
        X_tr, X_val = X_lgb.iloc[tr_idx], X_lgb.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        gbm = LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=31, random_state=random_state)
        gbm.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric='average_precision', callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
        p = gbm.predict_proba(X_val)[:, 1]
        ap = average_precision_score(y_val, p)
        lgbfold_scores.append(ap)

        try:
            imp = gbm.booster_.feature_importance(importance_type='gain')
        except Exception:
            imp = gbm.feature_importances_
        lgb_imp_accum += np.array(imp)

        print(f"Fold {fold+1}/{n_splits}: LightGBM AP={ap:.5f}")

    lgb_imp_mean = lgb_imp_accum / n_splits
    fi = pd.DataFrame({
        'feature': X_lgb.columns,
        'lightgbm_importance': lgb_imp_mean
    })
    return {'lgbfold_scores': lgbfold_scores, 'feature_importances': fi}

# Run 5-fold and 3-fold LGB experiments
res5 = run_lgb_experiment(n_splits=5, random_state=42)
res3 = run_lgb_experiment(n_splits=3, random_state=42)

# Write LightGBM report
with open('artifacts/lightgbm_baseline_report.md', 'w') as f:
    f.write('# LightGBM Baseline Report\n')
    f.write('5-fold scores: ' + str(res5['lgbfold_scores']) + '\n')
    f.write('5-fold mean: ' + str(np.mean(res5['lgbfold_scores'])) + ', std: ' + str(np.std(res5['lgbfold_scores'])) + '\n')
    f.write('3-fold scores: ' + str(res3['lgbfold_scores']) + '\n')
    f.write('3-fold mean: ' + str(np.mean(res3['lgbfold_scores'])) + ', std: ' + str(np.std(res3['lgbfold_scores'])) + '\n')

# Feature importance: include CatBoost column as NaN (skipped)
fi = res5['feature_importances'].copy()
fi['catboost_importance'] = np.nan
fi['catboost_rank'] = np.nan
fi['lightgbm_rank'] = fi['lightgbm_importance'].rank(ascending=False)
fi.to_csv('artifacts/baseline_feature_importance.csv', index=False)

# Baseline modeling report summarizing results
with open('artifacts/baseline_modeling_report.md', 'w') as f:
    f.write('# Baseline Modeling Report\n')
    f.write('Note: CatBoost was skipped in this run to avoid rerunning an already-computed model.\n')
    f.write('LightGBM 5-fold mean AP: {:.5f} (std {:.5f})\n'.format(np.mean(res5['lgbfold_scores']), np.std(res5['lgbfold_scores'])))
    f.write('LightGBM 3-fold mean AP: {:.5f} (std {:.5f})\n'.format(np.mean(res3['lgbfold_scores']), np.std(res3['lgbfold_scores'])))
    f.write('\nRecommendation: Use LightGBM baseline results and compare with existing CatBoost outputs in `artifacts/catboost_baseline_report.md` if present.\n')

print('LightGBM baseline complete; artifacts written to artifacts/')
