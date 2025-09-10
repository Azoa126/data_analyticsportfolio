# """
# Sentiment Analysis on Twitter Dataset
# Steps:
# 1. Load & clean dataset
# 2. Train Logistic Regression classifier
# 3. Evaluate model
# 4. Save model + vectorizer
# 5. Visualize results (distribution, confusion matrix, word clouds)
# 6. Predict on new tweets
# """

import pandas as pd
import re
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# ------------------------------
# 1. Load dataset
# ------------------------------
df = pd.read_csv("data/Twitter_Data.csv")  # adjust filename if needed
print("✅ Data loaded successfully!")
print(df.head())

# ------------------------------
# 2. Ensure correct column names
# ------------------------------
if "clean_text" in df.columns and "category" in df.columns:
    df = df.rename(columns={"clean_text": "text", "category": "label"})
elif not {"text", "label"}.issubset(df.columns):
    raise ValueError("Dataset must contain 'text' and 'label' columns.")

# Drop rows with missing labels
df = df.dropna(subset=["label"])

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
# 6. Train Logistic Regression
# ------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tf, y_train)
preds = model.predict(X_test_tf)

# ------------------------------
# 7. Results
# ------------------------------
print("\n✅ Model Evaluation")
print("Accuracy:", accuracy_score(y_test, preds))
print("\nClassification Report:\n", classification_report(y_test, preds))

# ------------------------------
# 8. Save Model + Vectorizer
# ------------------------------
os.makedirs("outputs", exist_ok=True)
joblib.dump(model, "outputs/sentiment_model.pkl")
joblib.dump(vect, "outputs/tfidf_vectorizer.pkl")
print("\n💾 Model + Vectorizer saved in outputs/")

# ------------------------------
# 9. Visualizations
# ------------------------------
# Sentiment distribution
plt.figure(figsize=(6,4))
df["label"].value_counts().sort_index().plot(kind="bar", color=["red","gray","green"])
plt.title("Sentiment Distribution (-1=Negative, 0=Neutral, 1=Positive)")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.savefig("outputs/sentiment_distribution.png", dpi=300)
plt.show()
plt.close()

# Confusion Matrix
cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Negative","Neutral","Positive"],
            yticklabels=["Negative","Neutral","Positive"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("outputs/confusion_matrix.png", dpi=300)
plt.show()
plt.close()

# Word Clouds
negative_text = " ".join(df[df["label"] == -1.0]["text"])
positive_text = " ".join(df[df["label"] == 1.0]["text"])

wc_neg = WordCloud(width=800, height=400, background_color="white", colormap="Reds").generate(negative_text)
wc_pos = WordCloud(width=800, height=400, background_color="white", colormap="Greens").generate(positive_text)

plt.figure(figsize=(10,5))
plt.imshow(wc_neg, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud - Negative Tweets")
plt.savefig("outputs/wordcloud_negative.png", dpi=300)
plt.show()

plt.figure(figsize=(10,5))
plt.imshow(wc_pos, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud - Positive Tweets")
plt.savefig("outputs/wordcloud_positive.png", dpi=300)
plt.show()

# ------------------------------
# 10. Predict on New Tweets
# ------------------------------
new_tweets = [
    "I love this!",
    "This is terrible!",
    "Meh, it's okay.",
    "Modi is doing great",
    "This is the worst decision ever"
]
new_clean = [clean_text(t) for t in new_tweets]
new_tf = vect.transform(new_clean)
predictions = model.predict(new_tf)

print("\n🔮 Predictions on new tweets:")
for tweet, label in zip(new_tweets, predictions):
    sentiment = { -1.0: "Negative", 0.0: "Neutral", 1.0: "Positive" }.get(label, str(label))
    print(f"Tweet: {tweet} → Sentiment: {sentiment}")
