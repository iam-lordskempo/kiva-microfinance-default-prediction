import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier
from scipy.sparse import hstack, csr_matrix
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('kiva_pycaret.csv')
y = df['status']

def clean_text(t):
    t = str(t)
    t = re.sub(r'<[^>]+>', ' ', t)          # strip HTML tags
    t = re.sub(r'&\w+;', ' ', t)             # strip HTML entities
    t = re.sub(r'\\r|\\n|\r|\n', ' ', t)     # strip newlines
    t = re.sub(r'font-family:[^;"\']+;?', ' ', t, flags=re.IGNORECASE)  # strip inline CSS remnants
    t = re.sub(r'\s+', ' ', t).strip()
    return t

df['en_clean'] = df['en'].apply(clean_text)

X_struct_restricted = pd.get_dummies(df[['country','sector','gender']], drop_first=True)
X_struct_restricted['loan_amount'] = df['loan_amount']

tfidf = TfidfVectorizer(max_features=300, stop_words='english', min_df=5, ngram_range=(1,2))
X_text_clean = tfidf.fit_transform(df['en_clean'])

feature_names = list(X_struct_restricted.columns) + list(tfidf.get_feature_names_out())
X_full = hstack([csr_matrix(X_struct_restricted.values.astype(float)), X_text_clean]).tocsr()

X_train, X_test, y_train, y_test = train_test_split(X_full, y, test_size=0.3, random_state=42, stratify=y)
model = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:,1]
auc = roc_auc_score(y_test, proba)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42), X_full, y, cv=skf, scoring='roc_auc', n_jobs=-1)

print(f"RESTRICTED structured + CLEANED TF-IDF text: holdout AUC={auc:.4f} | 5-fold CV AUC={cv_scores.mean():.4f} (std {cv_scores.std():.4f})")
print("(compare to pre-cleaning: holdout 0.9337 | CV 0.9365)")
print()

fi = pd.DataFrame({'feature': feature_names, 'importance': model.feature_importances_}).sort_values('importance', ascending=False)
print("=== Top 20 features after cleaning ===")
print(fi.head(20).to_string(index=False))
