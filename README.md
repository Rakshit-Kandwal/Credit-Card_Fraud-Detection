# Credit Card Fraud Detection

Predicts whether a card transaction is fraudulent, on a highly imbalanced dataset
(492 frauds in 284,807 transactions). Compares Logistic Regression, Logistic
Regression with SMOTE and Random Forest by PR-AUC, tunes the decision threshold
on training data only, and serves the best model with Streamlit.

https://credit-cardfraud-detection-ndbswggcdeannjdqfdyoxq.streamlit.app/

# Tech stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, imbalanced-learn, Streamlit

# Results (test data)

Best model: Random Forest
PR-AUC: 0.8011957643870846
Fraud precision: 0.9333333333333333
Fraud recall: 0.7368421052631579
  
## Run locally
1. Download `creditcard.csv` (Kaggle, "Credit Card Fraud Detection" by ULB) into this folder.
2. `pip install -r requirements.txt`
3. `python train.py`
4. `streamlit run app.py`

## Limitations
- V1 to V28 are anonymised PCA features, so inputs are uploaded as CSV.
- The train/test split is random, not by time.
