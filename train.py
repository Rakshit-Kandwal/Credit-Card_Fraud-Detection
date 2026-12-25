"""Train the fraud model from creditcard.csv and write the files the app needs."""
import json
from importlib.metadata import version, PackageNotFoundError

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline as make_smote_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("creditcard.csv").drop_duplicates()
X, y = df.drop(columns="Class"), df["Class"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
    "Logistic Regression + SMOTE": make_smote_pipeline(
        StandardScaler(), SMOTE(random_state=42), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = {}
for name, m in models.items():
    scores[name] = cross_val_score(m, X_train, y_train, cv=cv,
                                   scoring="average_precision").mean()
    print(f"{name}: CV PR-AUC {scores[name]:.3f}")

best_name = max(scores, key=scores.get)
model = models[best_name]

# Threshold comes from out-of-fold training predictions, never the test set
oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
precision, recall, thresholds = precision_recall_curve(y_train, oof)
f1 = 2 * precision * recall / (precision + recall + 1e-12)
threshold = float(thresholds[f1[:-1].argmax()])

model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= threshold).astype(int)

metrics = {
    "model": best_name,
    "threshold": threshold,
    "pr_auc": float(average_precision_score(y_test, proba)),
    "precision": float(precision_score(y_test, pred)),
    "recall": float(recall_score(y_test, pred)),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
}
print(json.dumps(metrics, indent=2))

joblib.dump({"model": model, "threshold": threshold, "features": list(X.columns)},
            "fraud_model.pkl", compress=3)
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# Demo file: unseen test rows, with far more fraud than in real life
test = X_test.assign(Class=y_test)
fraud, normal = test[test.Class == 1], test[test.Class == 0]
pd.concat([fraud.sample(min(10, len(fraud)), random_state=1),
           normal.sample(min(190, len(normal)), random_state=1)]
          ).sample(frac=1, random_state=1).to_csv("sample_transactions.csv", index=False)

# Pin the versions used for training so the server can load the model
lines = []
for pkg in ["streamlit", "pandas", "numpy", "scikit-learn", "imbalanced-learn", "joblib"]:
    try:
        lines.append(f"{pkg}=={version(pkg)}")
    except PackageNotFoundError:
        lines.append(pkg)
with open("requirements.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("Done: fraud_model.pkl, metrics.json, sample_transactions.csv, requirements.txt")
