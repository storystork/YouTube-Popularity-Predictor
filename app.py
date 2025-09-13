# app.py
import streamlit as st
import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix
import re

# ------------------- Load saved objects -------------------
model = joblib.load("models/popularity_model.pkl")
title_vectorizer = joblib.load("models/title_vectorizer.pkl")
tags_vectorizer = joblib.load("models/tags_vectorizer.pkl")
category_encoder = joblib.load("models/category_encoder.pkl")
scaler = joblib.load("models/scaler.pkl")


# ------------------- Helper functions -------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\|', ' ', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def predict_popularity(title, tags, category_id, publish_hour, publish_weekday):
    title_vec = title_vectorizer.transform([clean_text(title)])
    tags_vec = tags_vectorizer.transform([clean_text(tags)])
    category_vec = category_encoder.transform([[category_id]])
    is_weekend = int(publish_weekday in [5, 6])
    numeric_vec = csr_matrix(scaler.transform([[publish_hour, publish_weekday, is_weekend]]))
    X_new = hstack([title_vec, tags_vec, category_vec, numeric_vec])
    pred = model.predict(X_new)[0]
    prob = model.predict_proba(X_new).max()  # Confidence of prediction
    return pred, prob


# ------------------- Streamlit UI -------------------
st.set_page_config(page_title="YouTube Popularity Predictor", layout="centered")

st.title("YouTube Video Popularity Predictor")
st.markdown("Predict whether a video will be **Low**, **Medium**, or **High** in popularity.")

st.subheader("Enter Video Details:")

# Use columns to organize inputs
col1, col2 = st.columns(2)

with col1:
    title = st.text_input("Video Title:", placeholder="e.g., How to cook pasta")
    publish_hour = st.slider("Publish Hour:", 0, 23, 12, help="Hour of video publish (0=midnight, 23=11 PM)")

with col2:
    tags = st.text_input("Video Tags (comma-separated):", placeholder="e.g., food,cooking,recipe")
    publish_weekday = st.slider("Publish Weekday:", 0, 6, 2, help="0=Monday, 6=Sunday")

# Category dropdown
categories = {
    "Film & Animation": 1,
    "Autos & Vehicles": 2,
    "Music": 10,
    "Pets & Animals": 15,
    "Sports": 17,
    "Gaming": 20,
    "People & Blogs": 22,
    "Comedy": 23,
    "Entertainment": 24,
    "News & Politics": 25,
    "Howto & Style": 26,
    "Education": 27,
    "Science & Technology": 28
}
category_name = st.selectbox("Select Video Category:", list(categories.keys()))
category_id = categories[category_name]

# Predict button
if st.button("Predict"):
    prediction, confidence = predict_popularity(title, tags, category_id, publish_hour, publish_weekday)
    st.success(f"Predicted Popularity: **{prediction}**")
    st.info(f"Confidence: {confidence * 100:.2f}%")
