"""Run: streamlit run app/streamlit_app.py"""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from spam_detector.predict import SpamClassifier  # noqa: E402

MODEL_PATH = "models/spam_slp.joblib"

st.set_page_config(page_title="Spam Email Detector", page_icon="📧")
st.title("Spam Email Detector")
st.caption("Single layer perceptron with TF-IDF features. Paste an email below.")

if not os.path.exists(MODEL_PATH):
    st.error("No trained model found. Run the training command from the README first.")
    st.stop()


@st.cache_resource
def get_classifier():
    return SpamClassifier(MODEL_PATH)


text = st.text_area("Email text (subject and body)", height=220)
if st.button("Check email"):
    if not text.strip():
        st.warning("Please paste some text first.")
    else:
        result = get_classifier().classify(text)
        if result["label"] == "spam":
            st.error(f"Spam (score {result['spam_score']:.2f})")
        else:
            st.success(f"Not spam (score {result['spam_score']:.2f})")
