# Kiva Microfinance Loan Default Prediction: Data and Code

Supporting data and analysis code for "Predicting Microfinance Loan Default with Machine Learning and Text Analytics: Evidence from Kenya and Latin America" (Edeh & Raj, submitted to *Digital Finance*, 2026).

## Data

`kiva_loan_default_data.csv` — 6,818 completed Kiva microloans (Kenya, Ecuador, Dominican Republic), originally sourced from Kiva's public data snapshots (https://www.kiva.org/build/data-snapshots) via a curated classification-teaching subset. Columns: `country`, `en` (borrower loan narrative text), `gender`, `loan_amount`, `nonpayment` (risk-bearing party: lender or field partner), `sector`, `status` (1 = defaulted, 0 = repaid).

**Important:** this dataset is a curated, near-balanced subset (49.4% default / 50.6% repaid) used for classification-modeling exercises. It does NOT reflect Kiva's true platform-wide repayment rate, which is approximately 99%. See the paper's Data and Limitations sections for full discussion.

## Code

Run in order to reproduce all results reported in the paper:

1. `step1_baseline.py` — Logistic regression baseline and structured-feature ML classifiers (Random Forest, Gradient Boosting, XGBoost); 5-fold cross-validation
2. `step2_text.py` — Structured vs. structured+text model comparison, with and without the `nonpayment` variable
3. `step3_interpret.py` — Feature importance extraction and Kenya-specific vs. pooled model comparison
4. `step4_clean_text.py` — HTML-artifact text cleaning and re-test of text-augmented model
5. `step5_shap_figure.py` — SHAP interpretability figure generation (150 dpi draft version)
6. `step6_robustness.py` — Field-partner-name masking robustness check
7. `step7_full_clean.py` — Full-feature + cleaned-text model, consistency check
8. `step8_shap_hires.py` — Final SHAP figure at 300 dpi for publication

## Requirements

Python 3, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `shap`, `matplotlib`, `scipy`, `Pillow`.

```
pip install pandas numpy scikit-learn xgboost shap matplotlib scipy Pillow
```

## Citation

If you use this data or code, please cite the paper (full citation to be added upon publication) and Kiva's original data snapshot terms of use.
