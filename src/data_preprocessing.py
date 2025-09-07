# src/data_preprocessing.py

import os
import re
import pandas as pd
import spacy
import nltk
from nltk.corpus import stopwords

# Download stopwords if not already
nltk.download('stopwords')
STOPWORDS = set(stopwords.words('english'))

# Load spacy English model
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

# Path to dataset folder
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

def load_and_merge():
    """Load True.csv and Fake.csv, merge, and return a dataframe"""
    true_path = os.path.join(DATA_DIR, "True.csv")
    fake_path = os.path.join(DATA_DIR, "Fake.csv")

    df_true = pd.read_csv(true_path)
    df_fake = pd.read_csv(fake_path)

    df_true["label"] = 0   # Real news
    df_fake["label"] = 1   # Fake news

    # Add source column (optional, just for reference)
    df_true["source"] = "true"
    df_fake["source"] = "fake"

    df = pd.concat([df_true, df_fake], ignore_index=True)
    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")

    # Combine title + text
    df["content"] = df["title"] + ". " + df["text"]

    return df[["content", "label", "source"]]

def clean_text(text: str) -> str:
    """Basic text cleaning"""
    text = str(text).lower()
    text = re.sub(r"http\\S+|www\\.\\S+", "", text)      # remove urls
    text = re.sub(r"[^a-z0-9\\s]", " ", text)            # keep only alphanumeric
    text = re.sub(r"\\s+", " ", text).strip()            # remove extra spaces
    return text

def lemmatize_text(text: str) -> str:
    """Lemmatization with spacy, removing stopwords"""
    doc = nlp(text)
    lemmas = [token.lemma_ for token in doc if token.is_alpha and token.lemma_ not in STOPWORDS]
    return " ".join(lemmas)

if __name__ == "__main__":
    print("📥 Loading dataset...")
    df = load_and_merge()
    print("✅ Loaded dataset:", df.shape)

    print("🧹 Cleaning text...")
    df["clean"] = df["content"].apply(clean_text)

    print("🔍 Lemmatizing text (this may take a while)...")
    df["lemmatized"] = df["clean"].apply(lemmatize_text)

    out_path = os.path.join(DATA_DIR, "processed.csv")
    df.to_csv(out_path, index=False)
    print(f"✅ Saved processed dataset at {out_path}")
     