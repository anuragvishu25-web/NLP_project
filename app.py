import streamlit as st
import pandas as pd
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# =========================
# Load Dataset
# =========================
df = pd.read_csv("dataset.csv", encoding='utf-8', on_bad_lines='skip')

# =========================
# Clean Text
# =========================
def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.strip()
    return text

df['text'] = df['text'].apply(clean_text)

# =========================
# Label Conversion
# =========================
def convert_label(x):
    x = str(x).lower()
    if x in ['hope', 'joy', 'love']:
        return 1
    elif x in ['anger', 'sadness', 'fear']:
        return -1
    else:
        return 0

df['label'] = df['label'].apply(convert_label)

# =========================
# Train Model
# =========================
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['text'])
y = df['label']

model = LogisticRegression(max_iter=200)
model.fit(X, y)

# =========================
# Prediction Function
# =========================
def predict_sentiment(text):
    text = clean_text(text)
    text_vec = vectorizer.transform([text])
    pred = model.predict(text_vec)[0]

    if pred == 1:
        return "Positive 😊"
    elif pred == -1:
        return "Negative 😠"
    else:
        return "Neutral 😐"

# =========================
# 🎨 UI DESIGN
# =========================
st.set_page_config(page_title="Punjabi Sentiment Analyzer")

st.title("🧠 Punjabi Sentiment Analysis App")
st.write("Analyze Punjabi text sentiment using NLP")

user_input = st.text_area("✍️ Enter Punjabi Text:")

if st.button("Analyze Sentiment"):
    if user_input.strip() != "":
        result = predict_sentiment(user_input)
        st.success(f"Predicted Sentiment: {result}")
    else:
        st.warning("Please enter some text!")