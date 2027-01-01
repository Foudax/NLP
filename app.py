
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import ensure_nltk_resources, preprocess_text

PROJECT_DIR = Path(__file__).resolve().parent
SAVED_DIR = PROJECT_DIR / "saved_models"

st.set_page_config(page_title="COVID-19 Sentiment Analysis", page_icon="💬", layout="centered")
st.title("COVID-19 Tweet Sentiment Analysis")
st.write("Predict whether a tweet expresses Negative, Neutral, or Positive sentiment.")
st.caption("Models: BiLSTM, optional SimpleRNN, and fine-tuned DistilBERT.")

@st.cache_resource
def load_label_encoder():
    path = SAVED_DIR / "label_encoder.pkl"
    if not path.exists():
        raise FileNotFoundError("label_encoder.pkl was not found. Run the training notebook first.")
    with open(path, "rb") as file:
        return pickle.load(file)

@st.cache_resource
def load_keras_tokenizer():
    path = SAVED_DIR / "keras_tokenizer.pkl"
    if not path.exists():
        raise FileNotFoundError("keras_tokenizer.pkl was not found. Run the training notebook first.")
    with open(path, "rb") as file:
        return pickle.load(file)

@st.cache_resource
def load_sequence_config():
    path = SAVED_DIR / "sequence_config.json"
    if not path.exists():
        raise FileNotFoundError("sequence_config.json was not found. Run the training notebook first.")
    with open(path, encoding="utf-8") as file:
        return json.load(file)

@st.cache_resource
def load_keras_model(model_path: str):
    import tensorflow as tf
    return tf.keras.models.load_model(model_path, compile=False)

@st.cache_resource
def load_transformer(model_dir: str):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    return tokenizer, model, device

def available_models():
    models = []
    if (SAVED_DIR / "lstm_model.keras").exists():
        models.append("BiLSTM")
    if (SAVED_DIR / "rnn_model.keras").exists():
        models.append("SimpleRNN")
    if (SAVED_DIR / "distilbert_sentiment_model").is_dir():
        models.append("DistilBERT")
    return models

models = available_models()
if not models:
    st.warning(
        "No trained model files were found. Run COVID19_Sentiment_Analysis.ipynb from top to bottom "
        "to train the models and create the saved_models folder."
    )
    st.stop()

try:
    label_encoder = load_label_encoder()
except Exception as exc:
    st.error(str(exc))
    st.stop()

tweet = st.text_area(
    "Enter a tweet or any text",
    placeholder="Example: The healthcare workers are doing an amazing job!",
    height=150
)
selected_model = st.selectbox("Choose a model", models)

if st.button("Predict sentiment", type="primary", use_container_width=True):
    if not tweet.strip():
        st.warning("Please enter some text before predicting.")
        st.stop()

    try:
        with st.spinner("Analyzing text..."):
            if selected_model in ("BiLSTM", "SimpleRNN"):
                from tensorflow.keras.preprocessing.sequence import pad_sequences

                tokenizer = load_keras_tokenizer()
                config = load_sequence_config()
                model_file = "lstm_model.keras" if selected_model == "BiLSTM" else "rnn_model.keras"
                model = load_keras_model(str(SAVED_DIR / model_file))

                cleaned = preprocess_text(tweet)
                sequence = tokenizer.texts_to_sequences([cleaned])
                padded = pad_sequences(
                    sequence,
                    maxlen=int(config["max_len"]),
                    padding="post",
                    truncating="post"
                )
                probabilities = model.predict(padded, verbose=0)[0]

            else:
                import torch

                model_dir = str(SAVED_DIR / "distilbert_sentiment_model")
                transformer_tokenizer, transformer_model, device = load_transformer(model_dir)
                encoded = transformer_tokenizer(
                    tweet,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=128
                )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                with torch.no_grad():
                    logits = transformer_model(**encoded).logits
                    probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]

            probabilities = np.asarray(probabilities, dtype=float)
            predicted_index = int(np.argmax(probabilities))
            predicted_label = str(label_encoder.inverse_transform([predicted_index])[0])
            confidence = float(probabilities[predicted_index])

        st.subheader("Prediction")
        st.success(f"Predicted sentiment: **{predicted_label}**")
        st.metric("Confidence", f"{confidence:.1%}")

        probability_table = pd.DataFrame({
            "Sentiment": label_encoder.classes_,
            "Probability": probabilities
        }).sort_values("Probability", ascending=False)
        st.write("Class probabilities")
        st.dataframe(
            probability_table.style.format({"Probability": "{:.1%}"}),
            use_container_width=True,
            hide_index=True
        )
        st.bar_chart(probability_table.set_index("Sentiment")["Probability"])

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.info("Check that the training notebook completed successfully and all saved model files are present.")
