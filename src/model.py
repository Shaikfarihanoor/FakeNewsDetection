import pandas as pd
import numpy as np
import string
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report


# -----------------------------
# Load dataset
# -----------------------------
fake = pd.read_csv('data/Fake.csv')
true = pd.read_csv('data/True.csv')

# Add labels
fake['label'] = 0
true['label'] = 1

# Combine datasets
data = pd.concat([fake, true], axis=0)
data = data.sample(frac=1, random_state=42).reset_index(drop=True)


# -----------------------------
# Text cleaning
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\d', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

data['text'] = data['text'].apply(clean_text)


# -----------------------------
# Features & Labels
# -----------------------------
X = data['text']
y = data['label']


# -----------------------------
# TF-IDF (LIMIT FEATURES FOR SPEED)
# -----------------------------
vectorizer = TfidfVectorizer(
    stop_words='english',
    max_df=0.7,
    max_features=5000   # important for faster training
)

X = vectorizer.fit_transform(X)


# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# =============================
# 1️⃣ Random Forest
# =============================
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,     # limit depth to reduce training time
    n_jobs=1,         # avoid CPU overload
    random_state=42
)

rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))


# =============================
# 2️⃣ Bagging Classifier
# =============================
bag = BaggingClassifier(
    estimator=DecisionTreeClassifier(max_depth=10),
    n_estimators=10,   # reduced for faster training
    n_jobs=1,
    random_state=42
)

bag.fit(X_train, y_train)
bag_pred = bag.predict(X_test)

print("Bagging Classifier Accuracy:", accuracy_score(y_test, bag_pred))


# -----------------------------
# Classification Report
# -----------------------------
print("\nClassification Report (Random Forest):")
print(classification_report(y_test, rf_pred))
