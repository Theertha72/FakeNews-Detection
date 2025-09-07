import joblib
import pandas as pd
import re
import sys

# Load trained model and vectorizer
model = joblib.load(r"C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\models\fake_news_model.pkl")
vectorizer = joblib.load(r"C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\models\vectorizer.pkl")

# Simple preprocessing (similar to what you used before)
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # remove numbers/symbols
    return text

def predict_news(news_text):
    # Preprocess input
    cleaned_text = preprocess_text(news_text)
    
    # Transform using vectorizer
    transformed_text = vectorizer.transform([cleaned_text])
    
    # Predict
    prediction = model.predict(transformed_text)[0]
    
    if prediction == 0:
        return "FAKE"
    else:
        return "REAL"

if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_text = " ".join(sys.argv[1:])
    else:
        input_text = input("Enter news text: ")

    result = predict_news(input_text)
    print(f"\nPrediction: {result}")
