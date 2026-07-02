import os
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from catboost import CatBoostClassifier

os.makedirs('artifacts', exist_ok=True)

train = pd.read_csv('data/train.csv')

TARGET = 'scored_flag'
EXCLUDE = ['appearance_id', TARGET]

features = [c for c in train.columns if c not in EXCLUDE]
X = train[features].copy()
y = train[TARGET].copy()

# Identify categorical columns
cat_cols = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
for c in X.select_dtypes(include=['int64', 'int32']).columns:
    if X[c].nunique() < 50 and c not in cat_cols:
        cat_cols.append(c)

# Prepare CatBoost dataframe: convert categorical columns to string and fillna
X_cb = X.copy()
for c in cat_cols:
    if c in X_cb.columns:
        X_cb[c] = X_cb[c].astype(str).fillna('__NA__')

# Fill remaining NaNs in numeric columns with a sentinel
for c in X_cb.columns:
    if X_cb[c].isnull().any():
        if X_cb[c].dtype.kind in 'fiu':
            X_cb[c] = X_cb[c].fillna(-999999)
        else:
            X_cb[c] = X_cb[c].astype(str).fillna('__NA__')

# Run 5-fold stratified CV
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
fold_scores = []
importances_acc = np.zeros(len(X_cb.columns))
oof = np.zeros(len(X_cb))
best_iters = []

cat_feature_names = [c for c in X_cb.columns if c in cat_cols]

for fold, (tr_idx, val_idx) in enumerate(skf.split(X_cb, y)):
    X_tr, X_val = X_cb.iloc[tr_idx], X_cb.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

    model = CatBoostClassifier(iterations=2000, learning_rate=0.05, depth=6, eval_metric='PRAUC', random_seed=42, early_stopping_rounds=100, verbose=100, task_type='GPU')
    model.fit(X_tr, y_tr, eval_set=(X_val, y_val), cat_features=cat_feature_names, use_best_model=True)
    best_iters.append(model.get_best_iteration())
    p_val = model.predict_proba(X_val)[:,1]
    ap = average_precision_score(y_val, p_val)
    fold_scores.append(ap)
    importances_acc += np.array(model.get_feature_importance(type='FeatureImportance'))
    oof[val_idx] = p_val
    print(f"Fold {fold+1}: AP={ap:.5f}, best_iter={model.get_best_iteration()}")

# Save OOF predictions
pd.DataFrame({'index': train.index, 'oof_pred': oof}).to_csv('artifacts/catboost_oof.csv', index=False)

# Save feature importances
imp_mean = importances_acc / n_splits
fi = pd.DataFrame({'feature': X_cb.columns, 'catboost_importance': imp_mean})
fi['catboost_rank'] = fi['catboost_importance'].rank(ascending=False)
fi.to_csv('artifacts/catboost_feature_importance.csv', index=False)

# Merge into baseline_feature_importance.csv if exists
base_path = 'artifacts/baseline_feature_importance.csv'
if os.path.exists(base_path):
    base = pd.read_csv(base_path)
    merged = base.merge(fi, on='feature', how='left')
    # if catboost_importance present, fill
    merged['catboost_importance'] = merged['catboost_importance_y'].fillna(merged.get('catboost_importance_x')) if 'catboost_importance_y' in merged.columns else merged.get('catboost_importance')
    # cleanup
    merged = merged.loc[:, ~merged.columns.str.endswith('_x')]
    merged = merged.loc[:, ~merged.columns.str.endswith('_y')]
    # recompute ranks
    if 'catboost_importance' in merged.columns:
        merged['catboost_rank'] = merged['catboost_importance'].rank(ascending=False)
    merged.to_csv('artifacts/baseline_feature_importance.csv', index=False)
else:
    fi.to_csv('artifacts/baseline_feature_importance.csv', index=False)

# Save report
with open('artifacts/catboost_baseline_report.md', 'w') as f:
    f.write('# CatBoost 5-fold CV Report\n')
    f.write('Fold APs: ' + str(fold_scores) + '\n')
    f.write('Mean AP: {:.5f}, Std: {:.5f}\n'.format(np.mean(fold_scores), np.std(fold_scores)))
    f.write('Best iterations per fold: ' + str(best_iters) + '\n')

print('CatBoost CV complete; artifacts written to artifacts/')
