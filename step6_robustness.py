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

# Identify field partner names appearing in text to mask (proper nouns tied to institutions,
# identified from earlier TF-IDF top-feature inspection: esperanza, mifex, kiva itself)
PARTNER_TERMS = [
    r'\bkiva\b', r'\besperanza( international)?\b', r'\bmifex\b'
]

def mask_partners(t):
    for pat in PARTNER_TERMS:
        t = re.sub(pat, ' ', t, flags=re.IGNORECASE)
    t = re.sub(r'\s+', ' ', t).strip()
    return t

df['en_clean'] = df['en'].apply(clean_text)
df['en_masked'] = df['en_clean'].apply(mask_partners)

X_struct = pd.get_dummies(df[['country','sector','gender']], drop_first=True)
X_struct['loan_amount'] = df['loan_amount']

def run(name, text_col):
    tfidf = TfidfVectorizer(max_features=300, stop_words='english', min_df=5, ngram_range=(1,2))
    X_text = tfidf.fit_transform(df[text_col])
    X_full = hstack([csr_matrix(X_struct.values.astype(float)), X_text]).tocsr()
    X_train, X_test, y_train, y_test = train_test_split(X_full, y, test_size=0.3, random_state=42, stratify=y)
    model = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv = cross_val_score(GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42), X_full, y, cv=skf, scoring='roc_auc', n_jobs=-1)
    print(f"{name}: holdout AUC={auc:.4f} | 5-fold CV AUC={cv.mean():.4f} (std {cv.std():.4f})")
    # top terms surviving
    fi = pd.DataFrame({'feature': list(X_struct.columns)+list(tfidf.get_feature_names_out()), 'importance': model.feature_importances_}).sort_values('importance', ascending=False)
    print(fi.head(12).to_string(index=False))
    print()
    return cv.mean()

print("=== Robustness: partner-name-masked text vs cleaned-only text ===\n")
auc_clean = run("Restricted structured + cleaned text (partner names INCLUDED)", 'en_clean')
auc_masked = run("Restricted structured + MASKED text (partner names REMOVED)", 'en_masked')

print(f"AUC change from masking partner names: {auc_clean:.4f} -> {auc_masked:.4f}  (delta {auc_masked-auc_clean:+.4f})")
print(f"Structured-only baseline (no text at all): 0.8283 for reference")
