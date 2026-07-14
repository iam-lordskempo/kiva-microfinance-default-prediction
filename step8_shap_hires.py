import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier
from scipy.sparse import hstack, csr_matrix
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

X_struct = pd.get_dummies(df[['country','sector','gender']], drop_first=True)
X_struct['loan_amount'] = df['loan_amount']

tfidf = TfidfVectorizer(max_features=150, stop_words='english', min_df=8, ngram_range=(1,2))
X_text = tfidf.fit_transform(df['en_clean'])

feature_names = list(X_struct.columns) + list(tfidf.get_feature_names_out())
X_full = pd.DataFrame(hstack([csr_matrix(X_struct.values.astype(float)), X_text]).toarray(), columns=feature_names)

X_train, X_test, y_train, y_test = train_test_split(X_full, y, test_size=0.3, random_state=42, stratify=y)
model = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)

import shap
explainer = shap.TreeExplainer(model)
X_sample = X_test.sample(min(500, len(X_test)), random_state=42)
shap_values = explainer.shap_values(X_sample)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['savefig.dpi'] = 300

shap.summary_plot(shap_values, X_sample, show=False, max_display=15)
fig = plt.gcf()
fig.set_size_inches(10, 7)
plt.tight_layout()
plt.savefig('shap_summary_highres.png', dpi=300, bbox_inches='tight')
plt.close()

from PIL import Image
img = Image.open('shap_summary_highres.png')
print(f"Saved at {img.size} pixels, dpi metadata: {img.info.get('dpi')}")
