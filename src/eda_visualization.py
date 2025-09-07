import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load datasets
true_df = pd.read_csv(r"C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\data\True.csv")
fake_df = pd.read_csv(r"C:\Users\theer\OneDrive\Desktop\FakeNews-Detection\data\Fake.csv")

# Add labels
true_df['label'] = 1  # True News
fake_df['label'] = 0  # Fake News

# Merge datasets
df = pd.concat([true_df, fake_df], axis=0).reset_index(drop=True)

# Check class balance
sns.countplot(x="label", data=df)
plt.title("Distribution of True vs Fake News")
plt.show()

# Word count analysis
df['text_length'] = df['text'].apply(len)

plt.figure(figsize=(8,6))
sns.histplot(data=df, x='text_length', hue='label', bins=50, kde=True)
plt.title("Text Length Distribution for True vs Fake News")
plt.show()
