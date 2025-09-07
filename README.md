📰 **Fake News Detection using Machine Learning**
📌 **Overview**:

*With the rapid growth of online news and social media, misinformation spreads faster than ever. This project aims to detect fake news articles using Machine Learning (ML) and Natural Language Processing (NLP) techniques.
*The model learns from a labeled dataset of real and fake news and then predicts whether a given news headline/article is Real or Fake.

🔑 **Key Features**:

1)Preprocessing of raw text (stopword removal, tokenization, stemming/lemmatization)

2)TF-IDF vectorization for feature extraction

3)Multiple ML models (Logistic Regression, Naive Bayes, Random Forest, XGBoost)

4)Model comparison with accuracy, precision, recall, F1-score

5)User-friendly script to input your own news and check if it’s fake

6)Scalable pipeline → can be extended with live data (e.g., Twitter, News API

FakeNews-Detection/
│── data/               # (ignored in GitHub, contains dataset if any)
│── models/             # (ignored in GitHub, contains trained .pkl files)
│── src/
│   └── app.py          # Main Streamlit application
│── requirements.txt    # Python dependencies
│── README.md           # Project documentation
│── .gitignore          # Ignored files (models, datasets, cache)
│── images/             # Screenshots for GitHub

## 📦 Data & Preprocessing (detailed)

**Datasets used**  
- `True.csv` (real news) and `Fake.csv` (fake news). These are merged and labeled (`label`: typically `0` = fake, `1` = real).

**Cleaning steps**
- Fill missing titles/text, concatenate title + text into a single `content` field.
- Remove URLs and HTML artifacts.
- Lowercase and remove punctuation/non-alphanumeric characters.
- Remove extra whitespace.
- Remove stopwords (NLTK) and lemmatize tokens (spaCy) — saved in a `lemmatized` column so the same steps are reproducible during inference.

**Saved output**
- `processed.csv` containing `content`, `clean`, `lemmatized`, `label`, and any `source` column for traceability.

## 🔬 Exploratory Data Analysis (recommended visuals to include)

- **Label balance** (bar chart): show number of real vs fake articles.  
- **Word count histogram**: distribution of article lengths.  
- **Top tokens** (per-class): Top N tokens in real vs fake articles (bar charts).  
- **Word clouds**: visual word cloud for each class.  
- **Sample article inspection**: show concrete real/fake examples.

**Sreenshots of output in `images/` folder**
C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\images\image1.png
C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\images\image2.png
C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\images\image3.png
C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\images\image4.png
C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\images\image5.png

## 🧪 Feature Engineering & Modeling

**Primary features**
- TF-IDF vector representation of `lemmatized` text (max_features tuned).
- Optional numeric features to boost performance: word count, unique token ratio, sentiment polarity, readability indices, subjectivity, counts of named entities.

**Models explored**
- Baseline: Logistic Regression + TF-IDF — fast, interpretable.
- Tree-based: Random Forest, XGBoost — strong non-linear performance.
- (Future/optional) Transformers: fine-tune DistilBERT/BERT to improve generalization.

**Model selection**
- Evaluate models on a hold-out test set using precision, recall, F1-score and confusion matrix.
- Prefer models with balanced performance across classes (avoid models that achieve high accuracy by guessing the majority class).

**🔮 Prediction / Usage**

Run the prediction script:

python app.py

Enter news: "Government launches new digital initiative for farmers."
Prediction → REAL ✅
📈 Results

Accuracy: ~92%
Precision: 0.91
Recall: 0.90
F1-Score: 0.91
|                 | Predicted Fake | Predicted Real |
| --------------- | -------------- | -------------- |
| **Actual Fake** | 890            | 110            |
| **Actual Real** | 95             | 905            |

**🔮 Future Improvements**

Deploy as a web app (Flask/Streamlit)

Integrate with live news APIs

Use deep learning (LSTM, BERT, RoBERTa) for better generalization

Create a browser extension to flag fake news articles