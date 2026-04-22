# ================================
# 📦 Import Libraries
# ================================
import pandas as pd
import numpy as np
import re
import string
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ================================
# 📂 Load Dataset
# ================================
df = pd.read_csv("dataset.csv", encoding='utf-8', on_bad_lines='skip')

print("Columns:", df.columns)
print(df.head())

# ================================
# 🧹 Clean Text
# ================================
def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.strip()
    return text

df['text'] = df['text'].apply(clean_text)

# Remove null values
df.dropna(inplace=True)

# ================================
# 🎯 Label Mapping (IMPORTANT FIX)
def convert_label(x):
    if x.lower() in ['hope', 'joy', 'love']:
        return 1
    elif x.lower() in ['anger', 'sadness', 'fear']:
        return -1
    else:
        return 0

df['label'] = df['label'].apply(convert_label)
# ================================
# 🔤 Feature Extraction
# ================================
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['text'])
y = df['label']

# ================================
# ✂️ Train-Test Split
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================================
# 🤖 Model 1: Naive Bayes
# ================================
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

y_pred_nb = nb_model.predict(X_test)

print("\n=== Naive Bayes ===")
print("Accuracy:", accuracy_score(y_test, y_pred_nb))
print(classification_report(y_test, y_pred_nb))

# ================================
# 🤖 Model 2: Logistic Regression
# ================================
lr_model = LogisticRegression(max_iter=200)
lr_model.fit(X_train, y_train)

y_pred_lr = lr_model.predict(X_test)

print("\n=== Logistic Regression ===")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))

# ================================
# 📊 Confusion Matrix
# ================================
cm = confusion_matrix(y_test, y_pred_lr)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ================================
# 🧪 Prediction Function
# ================================
def predict_sentiment(text):
    text = clean_text(text)
    text_vec = vectorizer.transform([text])
    pred = lr_model.predict(text_vec)[0]

    if pred == 1:
        return "Positive 😊"
    elif pred == -1:
        return "Negative 😠"
    else:
        return "Neutral 😐"

# ================================
# 🔍 User Input Testing
# ================================
while True:
    user_input = input("\nEnter Punjabi text (or type 'exit'): ")
    
    if user_input.lower() == 'exit':
        break
    
    print("Sentiment:", predict_sentiment(user_input))