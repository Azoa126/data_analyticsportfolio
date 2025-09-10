"""
Sentiment Analysis on Google Play Store Reviews (Balanced)
- Loads Play Store reviews
- Converts ratings into sentiment labels (-1, 0, 1)
- Balances dataset using SMOTE
- Trains Logistic Regression
- Evaluates with classification report + confusion matrix
- Visualizes distribution and confusion matrix
"""

import pandas as pd
import re
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE   # <-- for balancing

# ------------------------------
# 1. Load dataset
# ------------------------------
df = pd.read_csv("data/apps.csv")  # adjust if needed
print("✅ Data loaded successfully!")

# ------------------------------
# 2. Prepare Sentiment Labels
# ------------------------------
df = df[["Reviews", "Rating"]].dropna()
df = df.rename(columns={"Reviews": "text", "Rating": "label"})

# Ratings → Sentiment mapping
df["label"] = df["label"].apply(lambda x: -1.0 if x <= 2 else (0.0 if x == 3 else 1.0))

# ------------------------------
# 3. Text Cleaning
# ------------------------------
def clean_text(s):
    s = str(s).lower()
    s = re.sub(r"http\S+", "", s)           # remove links
    s = re.sub(r"[^a-z0-9\s]", "", s)       # remove punctuation
    return s

df["text"] = df["text"].apply(clean_text)

# ------------------------------
# 4. Train/Test Split
# ------------------------------
X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------
# 5. TF-IDF Vectorization
# ------------------------------
vect = TfidfVectorizer(max_features=5000)
X_train_tf = vect.fit_transform(X_train)
X_test_tf = vect.transform(X_test)

# ------------------------------
# 6. Balance Dataset with SMOTE
# ------------------------------
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_tf, y_train)

print("Before SMOTE:", dict(pd.Series(y_train).value_counts()))
print("After SMOTE:", dict(pd.Series(y_train_bal).value_counts()))

# ------------------------------
# 7. Train Logistic Regression
# ------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_bal, y_train_bal)
preds = model.predict(X_test_tf)

# ------------------------------
# 8. Results
# ------------------------------
print("\n✅ Model Evaluation")
print("Accuracy:", accuracy_score(y_test, preds))
print("\nClassification Report:\n", classification_report(y_test, preds))

# ------------------------------
# 9. Visualizations
# ------------------------------
os.makedirs("outputs", exist_ok=True)

# Sentiment distribution (after balancing in training)
plt.figure(figsize=(6,4))
pd.Series(y_train_bal).value_counts().sort_index().plot(kind="bar", color=["red","gray","green"])
plt.title("Balanced Sentiment Distribution (-1=Negative, 0=Neutral, 1=Positive)")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.savefig("outputs/playstore_balanced_distribution.png", dpi=300)
plt.show()

# Confusion Matrix
cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Negative","Neutral","Positive"],
            yticklabels=["Negative","Neutral","Positive"])
plt.title("Confusion Matrix (Balanced Training)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("outputs/playstore_balanced_confusion_matrix.png", dpi=300)
plt.show()

# ------------------------------
# 10. Predict on New Reviews
# ------------------------------
new_reviews = [
    "This app is amazing and works perfectly!",
    "Terrible experience, it keeps crashing.",
    "It's okay, but needs improvement."
]
new_clean = [clean_text(r) for r in new_reviews]
new_tf = vect.transform(new_clean)
predictions = model.predict(new_tf)

print("\n🔮 Predictions on new reviews:")
for review, label in zip(new_reviews, predictions):
    sentiment = { -1.0: "Negative", 0.0: "Neutral", 1.0: "Positive" }.get(label, str(label))
    print(f"Review: {review} → Sentiment: {sentiment}")
