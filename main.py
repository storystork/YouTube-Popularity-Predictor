#main.py
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from scipy.sparse import hstack, csr_matrix
import joblib
import os


# Step 1: Load dataset
df = pd.read_csv("data/USvideos.zip")

# Step 2: Target feature - popularity
low_th = df['views'].quantile(0.33)
high_th = df['views'].quantile(0.66)
#print(low_th, high_th)

def popularity_category(views):
    if views < low_th:
        return "Low"
    elif views < high_th:
        return "Medium"
    else:
        return "High"

df['popularity'] = df['views'].apply(popularity_category)
print(df[["views", "popularity"]].head(5))

# Step 3: Extract numeric/time features from publish_time
df['publish_time'] = pd.to_datetime(df['publish_time'])
df['publish_hour'] = df['publish_time'].dt.hour
df['publish_weekday'] = df['publish_time'].dt.weekday
df['is_weekend'] = df['publish_weekday'].isin([5,6]).astype(int)

numeric_features = df[['publish_hour', 'publish_weekday', 'is_weekend']].values
scaler = StandardScaler()
numeric_features = scaler.fit_transform(numeric_features)

print(numeric_features[:5])

# Step 4a: Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\|', ' ', text)           # remove | separators
    text = re.sub(r'http\S+|www\S+', '', text) # remove URLs
    text = re.sub(r'[^a-z0-9\s]', ' ', text)   # remove non-alphanumeric chars
    text = re.sub(r'\s+', ' ', text).strip()   # remove extra spaces
    return text

df['title_clean'] = df['title'].apply(clean_text)
df['tags_clean'] = df['tags'].apply(clean_text)

# Step 4b: TF-IDF Vectorization (unigrams + bigrams)
title_vectorizer = TfidfVectorizer(stop_words='english', max_features=2000, ngram_range=(1,2))
title_features = title_vectorizer.fit_transform(df['title_clean'])

tags_vectorizer = TfidfVectorizer(stop_words='english', max_features=1000, ngram_range=(1,2))
tags_features = tags_vectorizer.fit_transform(df['tags_clean'])

# Step 4c: One-hot encode category_id
category_encoder = OneHotEncoder(handle_unknown='ignore')
category_features = category_encoder.fit_transform(df[['category_id']])

# Step 5: Combine all features
X = hstack([title_features, tags_features, category_features, csr_matrix(numeric_features)])
y = df['popularity']

# Step 6: Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 7: Train model
model = LogisticRegression(max_iter=500, solver='saga', multi_class="multinomial", n_jobs=-1)
model.fit(X_train, y_train)

# Step 8: Evaluate model
y_pred = model.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred, labels=["Low", "Medium", "High"])
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=["Low", "Medium", "High"], yticklabels=["Low", "Medium", "High"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()


# Step 9: Prediction function for new videos
def predict_popularity(title, tags, category_id, publish_hour, publish_weekday):
    title_vec = title_vectorizer.transform([clean_text(title)])
    tags_vec = tags_vectorizer.transform([clean_text(tags)])
    category_vec = category_encoder.transform([[category_id]])
    is_weekend = int(publish_weekday in [5, 6])

    # scale numeric features before stacking
    numeric_vec = scaler.transform([[publish_hour, publish_weekday, is_weekend]])
    numeric_vec = csr_matrix(numeric_vec)

    X_new = hstack([title_vec, tags_vec, category_vec, numeric_vec])
    return model.predict(X_new)[0]


# Example usage
example_title = "How to cook pasta"
example_tags = "food,cooking,recipe"
example_category_id = 24
example_hour = 15
example_weekday = 2

print("\nPredicted popularity for example video:",
      predict_popularity(example_title, example_tags, example_category_id, example_hour, example_weekday))


#Create a folder 'models' if not already present
os.makedirs("models", exist_ok=True)

# Save the trained objects
joblib.dump(model, "models/popularity_model.pkl")
joblib.dump(title_vectorizer, "models/title_vectorizer.pkl")
joblib.dump(tags_vectorizer, "models/tags_vectorizer.pkl")
joblib.dump(category_encoder, "models/category_encoder.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\nAll model objects saved successfully!")
