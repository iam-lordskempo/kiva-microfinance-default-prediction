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
    t = re.sub(r'<[^>]+>', ' ', t)
    t = re.sub(r'&\w+;', ' ', t)
    t = re.sub(r'\\r|\\n|\r|\n', ' ', t)
    t = re.sub(r'font-family:[^;"\']+;?', ' ', t, flags=re.IGNORECASE)
    t = re.sub(r'\s+', ' ', t).strip()
    return t

df['en_clean'] = df['en'].apply(clean_text)

X_struct_full = pd.get_dummies(df[['country','sector','gender','nonpayment']], drop_first=True)
X_struct_full['loan_amount'] = df['loan_amount']

tfidf = TfidfVectorizer(max_features=300, stop_words='english', min_df=5, ngram_range=(1,2))
X_text = tfidf.fit_transform(df['en_clean'])

X_full = hstack([csr_matrix(X_struct_full.values.astype(float)), X_text]).tocsr()

X_train, X_test, y_train, y_test = train_test_split(X_full, y, test_size=0.3, random_state=42, stratify=y)
model = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)
auc = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv = cross_val_score(GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42), X_full, y, cv=skf, scoring='roc_auc', n_jobs=-1)

print(f"FULL structured (incl. nonpayment) + CLEANED TF-IDF text: holdout AUC={auc:.4f} | 5-fold CV AUC={cv.mean():.4f} (std {cv.std():.4f})")
print("(previous pre-cleaning figure was: holdout 0.9822 | reported CV was not separately computed for that cell)")
