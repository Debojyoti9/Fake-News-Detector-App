# Import necessary libraries
import streamlit as st
import joblib
import re
from nltk.corpus import stopwords
import nltk

# --- Pre-loading Section ---
# Download stopwords if not already present
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')

# Load the saved model and vectorizer from disk
model = joblib.load('final_model.pkl')
vectorizer = joblib.load('final_vectorizer.pkl')
stop_words = set(stopwords.words('english'))

# --- Text Cleaning Function ---
# This MUST be the same function used in the training notebook
def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    text = text.split()
    text = [word for word in text if not word in stop_words]
    text = ' '.join(text)
    return text

# --- Streamlit User Interface ---
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")
st.title("📰 Fake News Detector")
st.write("Enter the text of a news article below to check if it's likely real or fake.")

# User input text area
user_input = st.text_area("News Article Text", height=200, placeholder="Paste the news article here...")

# Analyze button
if st.button("Analyze News"):
    if user_input:
        # 1. Clean the input
        cleaned_input = clean_text(user_input)
        
        # 2. Vectorize the cleaned input
        vectorized_input = vectorizer.transform([cleaned_input])
        
        # 3. Make a prediction
        prediction = model.predict(vectorized_input)
        
        # 4. Display the result
        st.subheader("Analysis Result")
        if prediction[0] == 0:
            st.success("✅ This looks like a Real News article.")
        else:
            st.error("🚨 This looks like a Fake News article.")
    else:
        st.warning("Please enter some text to analyze.")