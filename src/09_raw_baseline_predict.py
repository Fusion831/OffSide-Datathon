import os
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier

os.makedirs('artifacts', exist_ok=True)

TARGET = 'scored_flag'
EXCLUDE = ['appearance_id', TARGET]

print('Loading train and test data...')
train = pd.read_csv('data/train.csv', low_memory=False)
test = pd.read_csv('data/test.csv', low_memory=False)

features = [c for c in train.columns if c not in EXCLUDE]
print(f'Number of features: {len(features)}')

X = train[features].copy()
y = train[TARGET].copy()
X_test = test[features].copy()

# Identify categorical columns
cat_cols = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
for c in X.select_dtypes(include=['int64', 'int32']).columns:
    if X[c].nunique() < 50 and c not in cat_cols:
        cat_cols.append(c)

print(f'Number of categorical columns: {len(cat_cols)}')

# Preprocess categorical columns
for c in cat_cols:
    X[c] = X[c].astype(str).fillna('__NA__')
    X_test[c] = X_test[c].astype(str).fillna('__NA__')

# Fill remaining NaNs in numeric columns with a sentinel
for c in X.columns:
    if X[c].isnull().any():
        if X[c].dtype.kind in 'fiu':
            sentinel = -999999
            X[c] = X[c].fillna(sentinel)
            X_test[c] = X_test[c].fillna(sentinel)
        else:
            X[c] = X[c].astype(str).fillna('__NA__')
            X_test[c] = X_test[c].astype(str).fillna('__NA__')

print('Training CatBoost on full train data using GPU...')
model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.05,
    depth=6,
    eval_metric='PRAUC',
    random_seed=42,
    task_type='GPU',
    verbose=100
)
model.fit(X, y, cat_features=cat_cols)

print('Predicting on test set...')
preds = model.predict_proba(X_test)[:, 1]

# Check output alignment
submission = pd.read_csv('data/sample_submission.csv', low_memory=False)
assert len(submission) == len(preds), "Prediction length mismatch!"

out = submission[['appearance_id']].copy()
out['scored_flag'] = preds

# Save predictions
out.to_csv('artifacts/raw_baseline_predictions.csv', index=False)
out.to_csv('artifacts/sample_submission_predictions.csv', index=False)

print('Raw baseline predictions saved successfully to artifacts/raw_baseline_predictions.csv and artifacts/sample_submission_predictions.csv')
