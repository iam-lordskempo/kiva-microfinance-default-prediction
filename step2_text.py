import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from scipy.sparse import hstack, csr_matrix
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('kiva_pycaret.csv')

# Basic text-derived interpretable features
df['text_length'] = df['en'].str.len()
df['word_count'] = df['en'].str.split().str.len()
df['exclaim_count'] = df['en'].str.count('!')
df['has_children_mention'] = df['en'].str.lower().str.contains('child').astype(int)
df['has_group_mention'] = df['en'].str.lower().str.contains('group').astype(int)

y = df['status']

# Structured features (FULL, including nonpayment) and (RESTRICTED, excluding nonpayment - simulates a new/unfamiliar platform without partner risk classification)
X_struct_full = pd.get_dummies(df[['country','sector','gender','nonpayment']], drop_first=True)
X_struct_full['loan_amount'] = df['loan_amount']

X_struct_restricted = pd.get_dummies(df[['country','sector','gender']], drop_first=True)
X_struct_restricted['loan_amount'] = df['loan_amount']

# TF-IDF on narrative text
tfidf = TfidfVectorizer(max_features=300, stop_words='english', min_df=5, ngram_range=(1,2))
X_text = tfidf.fit_transform(df['en'].fillna(''))

text_extra = df[['text_length','word_count','exclaim_count','has_children_mention','has_group_mention']]

def run_config(name, X_dense, X_sparse_text=None):
    if X_sparse_text is not None:
        X_full = hstack([csr_matrix(X_dense.values.astype(float)), X_sparse_text]).tocsr()
    else:
        X_full = X_dense.values
    X_train, X_test, y_train, y_test = train_test_split(X_full, y, test_size=0.3, random_state=42, stratify=y)
    model = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, proba)
    # 5-fold CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42), X_full, y, cv=skf, scoring='roc_auc', n_jobs=-1)
    print(f"{name}: holdout AUC={auc:.4f} | 5-fold CV AUC={cv_scores.mean():.4f} (std {cv_scores.std():.4f})")
    return auc, cv_scores.mean()

print("=== Comparing structured-only vs structured+text, WITH and WITHOUT the nonpayment (partner risk) variable ===\n")

run_config("A. FULL structured (incl. nonpayment) - GBM baseline", X_struct_full)
run_config("B. FULL structured + text_extra features", pd.concat([X_struct_full.reset_index(drop=True), text_extra.reset_index(drop=True)], axis=1))
run_config("C. FULL structured + TF-IDF text", X_struct_full, X_text)

print()
run_config("D. RESTRICTED structured (excl. nonpayment) - GBM baseline", X_struct_restricted)
run_config("E. RESTRICTED structured + text_extra features", pd.concat([X_struct_restricted.reset_index(drop=True), text_extra.reset_index(drop=True)], axis=1))
run_config("F. RESTRICTED structured + TF-IDF text", X_struct_restricted, X_text)
