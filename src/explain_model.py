# src/explain_model.py
import shap
import joblib
import matplotlib.pyplot as plt

# Load trained model and vectorizer using joblib
model = joblib.load(r"C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\models\fake_news_model.pkl")
vectorizer = joblib.load(r"C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\models\vectorizer.pkl")

print("✅ Model and vectorizer loaded successfully!")

# Sample news examples
sample_texts = [
    "Breaking: Government announces new policy for farmers",
    "Shocking! Celebrity caught in fake scandal",
    "NASA confirms discovery of new planet in solar system"
]

# Vectorize the samples
X_sample = vectorizer.transform(sample_texts)

# Create SHAP explainer (works for sklearn linear models like LogisticRegression)
explainer = shap.Explainer(model, X_sample)

# Calculate SHAP values for the sample texts
shap_values = explainer(X_sample)

# Print predictions + show explanations
for i, text in enumerate(sample_texts):
    pred = model.predict(X_sample[i])[0]
    label = "FAKE" if pred == 1 else "REAL"

    print(f"\n📰 Text: {text}")
    print(f"Prediction: {label}")
 
    # Bar plot explanation
    shap.plots.bar(shap_values[i], max_display=10)
    plt.show()
