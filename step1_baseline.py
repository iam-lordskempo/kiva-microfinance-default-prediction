import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, classification_report
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('kiva_pycaret.csv')

# Structured features
X = pd.get_dummies(df[['country','sector','gender','nonpayment']], drop_first=True)
X['loan_amount'] = df['loan_amount']
y = df['status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

results = {}

def evaluate(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:,1]
    res = {
        'AUC': roc_auc_score(y_test, proba),
        'Accuracy': accuracy_score(y_test, pred),
        'Precision': precision_score(y_test, pred),
        'Recall': recall_score(y_test, pred),
        'F1': f1_score(y_test, pred)
    }
    results[name] = res
    print(f"--- {name} ---")
    for k,v in res.items():
        print(f"  {k}: {v:.4f}")
    print()
    return model

# Scale for logistic regression
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

logit = evaluate('Logistic Regression (baseline)', LogisticRegression(max_iter=2000), X_train_s, X_test_s, y_train, y_test)

# Logistic regression coefficients / odds ratios
coef_df = pd.DataFrame({
    'feature': X.columns,
    'coef': logit.coef_[0],
    'odds_ratio': np.exp(logit.coef_[0])
}).sort_values('coef', ascending=False)
print("=== Logistic regression coefficients (top and bottom) ===")
print(coef_df.head(8))
print(coef_df.tail(8))
print()

rf = evaluate('Random Forest', RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1), X_train, X_test, y_train, y_test)

gbm = evaluate('Gradient Boosting', GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42), X_train, X_test, y_train, y_test)

try:
    import xgboost as xgb
    xgbm = evaluate('XGBoost', xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42, eval_metric='logloss'), X_train, X_test, y_train, y_test)
except Exception as e:
    print("XGBoost failed:", e)

# 5-fold CV AUC for robustness (on RF and GBM and logit)
print("=== 5-fold CV AUC (structured features only) ===")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model, Xd in [('Logit', LogisticRegression(max_iter=2000), X), ('RF', RandomForestClassifier(n_estimators=300,max_depth=8,random_state=42,n_jobs=-1), X), ('GBM', GradientBoostingClassifier(n_estimators=300,max_depth=3,learning_rate=0.05,random_state=42), X)]:
    if name=='Logit':
        Xd_use = scaler.fit_transform(X)
    else:
        Xd_use = X
    scores = cross_val_score(model, Xd_use, y, cv=skf, scoring='roc_auc', n_jobs=-1)
    print(f"{name}: mean AUC={scores.mean():.4f} std={scores.std():.4f}")

# Feature importance from RF
print()
print("=== Random Forest feature importances (top 10) ===")
fi = pd.DataFrame({'feature': X.columns, 'importance': rf.feature_importances_}).sort_values('importance', ascending=False)
print(fi.head(10))

import pickle
with open('results_structured.pkl','wb') as f:
    pickle.dump({'results':results,'coef_df':coef_df,'fi':fi}, f)
