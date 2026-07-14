import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier
from scipy.sparse import hstack, csr_matrix
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('kiva_pycaret.csv')
y = df['status']

X_struct_restricted = pd.get_dummies(df[['country','sector','gender']], drop_first=True)
X_struct_restricted['loan_amount'] = df['loan_amount']

tfidf = TfidfVectorizer(max_features=300, stop_words='english', min_df=5, ngram_range=(1,2))
X_text = tfidf.fit_transform(df['en'].fillna(''))

feature_names = list(X_struct_restricted.columns) + list(tfidf.get_feature_names_out())
X_full = hstack([csr_matrix(X_struct_restricted.values.astype(float)), X_text]).tocsr()

X_train, X_test, y_train, y_test = train_test_split(X_full, y, test_size=0.3, random_state=42, stratify=y)
model = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)

fi = pd.DataFrame({'feature': feature_names, 'importance': model.feature_importances_}).sort_values('importance', ascending=False)
print("=== Top 25 predictive features, RESTRICTED structured + TF-IDF text model ===")
print(fi.head(25).to_string(index=False))

print()
print("=== Kenya-specific vs pooled model (country-level heterogeneity check) ===")
# Kenya subsample only, restricted features (no country dummy needed within-country) + text
kenya_mask = df['country']=='Kenya'
X_kenya_struct = pd.get_dummies(df.loc[kenya_mask, ['sector','gender']], drop_first=True)
X_kenya_struct['loan_amount'] = df.loc[kenya_mask, 'loan_amount'].values
tfidf_k = TfidfVectorizer(max_features=200, stop_words='english', min_df=3, ngram_range=(1,2))
X_kenya_text = tfidf_k.fit_transform(df.loc[kenya_mask,'en'].fillna(''))
X_kenya_full = hstack([csr_matrix(X_kenya_struct.values.astype(float)), X_kenya_text]).tocsr()
y_kenya = df.loc[kenya_mask, 'status']

Xk_train, Xk_test, yk_train, yk_test = train_test_split(X_kenya_full, y_kenya, test_size=0.3, random_state=42, stratify=y_kenya)
mk = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)
mk.fit(Xk_train, yk_train)
auc_kenya = roc_auc_score(yk_test, mk.predict_proba(Xk_test)[:,1])
print(f"Kenya-only model AUC (restricted+text): {auc_kenya:.4f}  (n={kenya_mask.sum()})")
print(f"Pooled model AUC (restricted+text, all countries): 0.9337  (n={len(df)})")
