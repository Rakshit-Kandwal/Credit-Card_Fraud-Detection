# Credit Card Fraud Detection

## Project Overview
This project detects fraudulent credit card transactions from a dataset of 284,807 transactions, out of which only 492 (0.172%) were fraudulent. The dataset is highly imbalanced, which makes fraud detection challenging.

## Tech Stack
- Python, Pandas, NumPy, Matplotlib, Seaborn
- Scikit-learn - Isolation Forest

## Key Steps
1.  *Exploratory Data Analysis (EDA):* Analyzed class distribution. Found data is 99.83% imbalanced.
2.  *Feature Scaling:* Scaled Time and Amount features using StandardScaler.
3.  *Model Building:* Used Isolation Forest (Unsupervised Learning) because in real-world scenarios, fraud labels are often unavailable.
4.  *Evaluation:* Did not rely on Accuracy. Evaluated using Precision, Recall, and Confusion Matrix.

## Results
- *Fraud Precision:* 0.33
- *Fraud Recall:* 0.34
- *Confusion Matrix:* [[56797, 67], [65, 33]]

## Conclusion
Accuracy of 1.00 is misleading due to high class imbalance. Precision and Recall are the correct metrics for fraud detection problems.

## Dataset
[Kaggle - Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)