"""
Credit Card Fraud Detection - Complete
Includes:
1. Anomaly Detection (EDA + Isolation Forest)
2. Machine Learning Models (Logistic Regression, Random Forest)
3. Feature Engineering (scaling + SMOTE)
4. Real-time Monitoring simulation
5. Scalability notes
"""

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    accuracy_score,
)

from imblearn.over_sampling import SMOTE

# ------------------------------
# Load Dataset
# ------------------------------
df = pd.read_csv("data/creditcard.csv")
print("✅ Data loaded successfully!")
print(df.head())

os.makedirs("outputs", exist_ok=True)

# ============================================================
# 1. Anomaly Detection (EDA + Isolation Forest)
# ============================================================
print("\n🔍 Step 1: Anomaly Detection")

print(df["Class"].value_counts())

plt.figure(figsize=(6,4))
sns.countplot(x="Class", data=df, palette="Set2")
plt.title("Fraud vs Normal Transactions")
plt.savefig("outputs/fraud_class_distribution.png", dpi=300)
plt.show()

# Distribution by Amount
plt.figure(figsize=(8,5))
sns.histplot(df[df["Class"]==0]["Amount"], bins=100, color="green", label="Normal", alpha=0.6)
sns.histplot(df[df["Class"]==1]["Amount"], bins=100, color="red", label="Fraud", alpha=0.6)
plt.legend()
plt.title("Transaction Amount Distribution")
plt.savefig("outputs/fraud_amount_distribution.png", dpi=300)
plt.show()

# Isolation Forest for anomaly detection
iso = IsolationForest(contamination=0.001, random_state=42)
y_pred_iso = iso.fit_predict(df.drop("Class", axis=1))
y_pred_iso = [1 if x == -1 else 0 for x in y_pred_iso]  # -1=outlier

print("\nIsolation Forest Results (unsupervised):")
print(classification_report(df["Class"], y_pred_iso, zero_division=0))

# ============================================================
# 2. Machine Learning Models
# ============================================================
print("\n🤖 Step 2: Machine Learning Models")

X = df.drop("Class", axis=1)
y = df["Class"]

# ============================================================
# 3. Feature Engineering
# ============================================================
print("\n⚙️ Step 3: Feature Engineering")

scaler = StandardScaler()
X[["Time", "Amount"]] = scaler.fit_transform(X[["Time", "Amount"]])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Balance classes
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

print("Before SMOTE:", y_train.value_counts().to_dict())
print("After SMOTE:", y_train_bal.value_counts().to_dict())

# ============================================================
# Train Supervised Models
# ============================================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_bal, y_train_bal)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    print(f"{name} → Accuracy: {acc:.4f}, ROC-AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred))

    results[name] = {"model": model, "y_pred": y_pred, "y_prob": y_prob}

# ============================================================
# 4. Real-time Monitoring Simulation
# ============================================================
print("\n⏱️ Step 4: Real-time Monitoring Simulation")

# Pick best model
best_model_name = max(results, key=lambda k: roc_auc_score(y_test, results[k]["y_prob"]))
best_model = results[best_model_name]["model"]

sample = X_test.iloc[0:1]
pred = best_model.predict(sample)[0]
prob = best_model.predict_proba(sample)[0][1]
print(f"New transaction → Predicted: {'Fraud' if pred==1 else 'Normal'} (Prob={prob:.2f})")

# ============================================================
# 5. Scalability
# ============================================================
print("\n📈 Step 5: Scalability")
print("- Use Spark or Dask for distributed fraud detection")
print("- Deploy models via REST APIs or streaming pipelines")
print("- Monitor drift & retrain models regularly")

# ============================================================
# Confusion Matrix & ROC Curve
# ============================================================
y_pred = results[best_model_name]["y_pred"]
y_prob = results[best_model_name]["y_prob"]

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Normal","Fraud"],
            yticklabels=["Normal","Fraud"])
plt.title(f"Confusion Matrix - {best_model_name}")
plt.savefig("outputs/fraud_confusion_matrix.png", dpi=300)
plt.show()

fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.figure(figsize=(7,5))
plt.plot(fpr, tpr, label=f"{best_model_name} (AUC={roc_auc_score(y_test,y_prob):.3f})")
plt.plot([0,1],[0,1],"--",color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Fraud Detection")
plt.legend()
plt.savefig("outputs/fraud_roc_curve.png", dpi=300)
plt.show()
