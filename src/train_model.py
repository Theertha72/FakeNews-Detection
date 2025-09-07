# src/train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Load processed features
data = pd.read_csv(r"C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\data\processed.csv")


# X = text data, y = labels
X = data["lemmatized"]
y = data["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert text to TF-IDF features
vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train Logistic Regression model
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train_tfidf, y_train)

# Predictions
y_pred = log_reg.predict(X_test_tfidf)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Ensure models folder exists
os.makedirs(r"C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\models", exist_ok=True)

# Save model and vectorizer with joblib
joblib.dump(log_reg, r"C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\models\fake_news_model.pkl")
joblib.dump(vectorizer, r"C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\models\vectorizer.pkl")

print("✅ Model and vectorizer saved in 'models/' folder")
