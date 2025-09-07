# src/app.py
import streamlit as st
import joblib
import pandas as pd
import re
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from textblob import TextBlob
import os

# ----------- Load Model + Vectorizer -----------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # project root
MODEL_DIR = os.path.join(BASE_DIR, "models")

model_path = os.path.join(MODEL_DIR, r"C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\models\fake_news_model.pkl")
vectorizer_path = os.path.join(MODEL_DIR, r"C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\models\vectorizer.pkl")

if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
    raise FileNotFoundError("❌ Model or vectorizer file not found in 'models/' folder")

model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

# ----------- Preprocessing -----------
def clean_text(text):
    text = re.sub(r"http\S+", "", text)  
    text = re.sub(r"[^a-zA-Z]", " ", text)  
    text = text.lower()
    return text

# Prediction
def predict_news(text):
    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])
    proba = model.predict_proba(X)[0][1]
    label = "📰 REAL" if proba > 0.5 else "🚨 FAKE"
    return label, proba

# Sentiment
def get_sentiment(text):
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    if polarity > 0:
        return "😊 Positive"
    elif polarity < 0:
        return "😠 Negative"
    else:
        return "😐 Neutral"

# WordCloud
def plot_wordcloud(text):
    wc = WordCloud(width=600, height=400, background_color="white").generate(text)
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    st.pyplot(plt)

# ----------- Streamlit UI -----------
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")

st.markdown("<h1 style='text-align:center; color:#FF4B4B;'>📰 Fake News Detection App</h1>", unsafe_allow_html=True)
st.write("### Detect fake news with explainability, sentiment analysis, and more!")

# -------- Single News --------
news_input = st.text_area("✍️ Enter News Text:", height=150)

if st.button("🔍 Analyze News"):
    if news_input.strip() == "":
        st.warning("Please enter some news text.")
    else:
        # Prediction
        label, proba = predict_news(news_input)
        st.success(f"### Prediction: {label}")
        st.progress(int(proba * 100))

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Fake Probability", f"{proba*100:.2f}%")
            st.metric("Real Probability", f"{(1-proba)*100:.2f}%")
            st.info(f"Sentiment: {get_sentiment(news_input)}")

        with col2:
            st.subheader("Keyword WordCloud")
            plot_wordcloud(news_input)

# -------- Batch Prediction (CSV) --------
st.write("## 📂 Upload CSV for Bulk Prediction")
file = st.file_uploader("Upload a CSV with a 'content' column", type=["csv"])
if file is not None:
    df = pd.read_csv(file)
    if "content" in df.columns:
        df["prediction"], df["probability"] = zip(*df["content"].map(lambda x: predict_news(str(x))))
        st.dataframe(df.head())
        st.download_button("⬇️ Download Results", df.to_csv(index=False).encode("utf-8"), "results.csv", "text/csv")
    else:
        st.error("CSV must have a column named 'content'.")

# -------- New Feature: Multi-News Analyzer --------
st.write("## 🗞️ Multiple News Analyzer (Paste Headlines/Articles)")
multi_input = st.text_area("Paste multiple news items (one per line):", height=200, placeholder="Enter multiple news items...\nOne per line...")

if st.button("🚀 Analyze Multiple News"):
    if multi_input.strip() == "":
        st.warning("Please enter at least one news item.")
    else:
        news_list = [line.strip() for line in multi_input.split("\n") if line.strip()]
        results = []

        for news in news_list:
            label, proba = predict_news(news)
            sentiment = get_sentiment(news)
            results.append({
                "News": news,
                "Prediction": label,
                "Confidence": f"{proba*100:.2f}%",
                "Sentiment": sentiment
            })

        results_df = pd.DataFrame(results)
        st.success("✅ Analysis complete!")
        st.dataframe(results_df)

        # Pie chart summary
        counts = results_df["Prediction"].value_counts()
        fig, ax = plt.subplots()
        ax.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90)
        ax.set_title("Overall Prediction Distribution")
        st.pyplot(fig)

        # Download option
        st.download_button(
            "⬇️ Download Multi-News Results",
            results_df.to_csv(index=False).encode("utf-8"),
            "multi_news_results.csv",
            "text/csv"
        )

st.markdown("---")
st.caption("Built with ❤️ using Streamlit ")
