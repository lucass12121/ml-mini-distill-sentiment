import streamlit as st
import torch
from transformers import AutoTokenizer
from src.student import BiLSTMClassifier
from src.config import RUNS_DIR, DEFAULT_TEACHER

st.set_page_config(page_title="Mini Distilled Sentiment", layout="centered")

@st.cache_resource
def load_student():
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_TEACHER, use_fast=True)
    model = BiLSTMClassifier(vocab_size=tokenizer.vocab_size, pad_idx=tokenizer.pad_token_id or 0)
    model.load_state_dict(torch.load(RUNS_DIR / "student.pt", map_location="cpu"))
    model.eval()
    return tokenizer, model

tokenizer, model = load_student()

st.title("🪶 Mini Distilled Sentiment")
text = st.text_area("Enter a sentence:", "I really enjoyed this movie, it was fun!")

if st.button("Predict"):
    with st.spinner("Running..."):
        enc = tokenizer([text], truncation=True, padding="max_length", max_length=128, return_tensors="pt")
        with torch.no_grad():
            logits = model(enc["input_ids"])
            prob = torch.softmax(logits, dim=-1)[0].tolist()
        st.write({"negative": float(prob[0]), "positive": float(prob[1])})
