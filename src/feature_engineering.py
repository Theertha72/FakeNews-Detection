import pandas as pd
from textblob import TextBlob
import textstat

# Load dataset
true_df = pd.read_csv(r"C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\data\True.csv")
fake_df = pd.read_csv(r"C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\data\Fake.csv")

true_df['label'] = 1
fake_df['label'] = 0

df = pd.concat([true_df, fake_df], axis=0).reset_index(drop=True)

# Sentiment polarity
df['sentiment'] = df['text'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)

# Subjectivity
df['subjectivity'] = df['text'].apply(lambda x: TextBlob(str(x)).sentiment.subjectivity)

# Readability (Flesch Reading Ease score)
df['readability'] = df['text'].apply(lambda x: textstat.flesch_reading_ease(str(x)))

# Word count
df['word_count'] = df['text'].apply(lambda x: len(str(x).split()))

# Save processed data
df.to_csv("data/processed_features.csv", index=False)

print("✅ Feature engineering complete. File saved at data/processed_features.csv")
