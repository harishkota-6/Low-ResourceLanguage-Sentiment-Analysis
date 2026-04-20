import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
import os
import gdown
import zipfile

MODEL_PATH = "sentiment_model"
ZIP_PATH = "model.zip"

# ✅ Cache model (important for performance)
@st.cache_resource
def load_model():
    # Download model if not present
    if not os.path.exists(MODEL_PATH):
        if not os.path.exists(ZIP_PATH):
            print("Downloading model...")
            url = "https://drive.google.com/uc?id=1fHckUl1IYFWtJxjPvfDkTT9FBfeg0kif"
            gdown.download(url, ZIP_PATH, quiet=False)

        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(".")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

    return tokenizer, model


tokenizer, model = load_model()

# UI
st.title("🌍 Sentiment Analysis App")
st.write("Using fine-tuned multilingual model")

user_input = st.text_area("Enter your text here:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        inputs = tokenizer(
            user_input,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=1).detach().numpy()[0]

        neg, neu, pos = probs

        # Neutral handling
        if abs(neg - pos) < 0.15:
            prediction = "Neutral"
        else:
            prediction = ["Negative", "Neutral", "Positive"][probs.argmax()]

        st.success(f"Prediction: {prediction}")
        st.write(f"Confidence: {max(probs):.2f}")