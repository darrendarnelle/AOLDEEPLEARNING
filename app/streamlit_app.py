"""Run: py -m streamlit run app/streamlit_app.py"""
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from spam_detector.predict import SpamClassifier  # noqa: E402

MODEL_PATH = "models/spam_slp.joblib"
EXAMPLES = {
    "(none)": "",
    "Obvious spam": "WIN a FREE prize now!!! Click http://claim.example to get $1000 cash. Limited offer, act now!",
    "Normal work email": "Hi Sam, attached are the notes from yesterday's call. Can we move the review to Friday at 3pm?",
    "Tricky: newsletter": "Your weekly digest: 5 articles you may like, plus a 20% discount on your next order.",
}

st.set_page_config(page_title="Spam Email Detector", page_icon="📧")
st.title("Spam Email Detector")
st.caption("Single layer perceptron with TF-IDF features, trained on the Enron-Spam dataset (English).")

if not os.path.exists(MODEL_PATH):
    st.error("No trained model found. Run the training command from the README first.")
    st.stop()


@st.cache_resource
def get_classifier():
    return SpamClassifier(MODEL_PATH)


clf = get_classifier()
threshold = st.sidebar.slider("Spam threshold", 0.05, 0.95, 0.5, 0.05,
                              help="Higher means fewer emails are marked as spam.")
tab1, tab2 = st.tabs(["Check one email", "Check many (CSV)"])

with tab1:
    choice = st.selectbox("Load an example", list(EXAMPLES))
    if choice != st.session_state.get("last_example"):
        st.session_state["text"] = EXAMPLES[choice]
        st.session_state["last_example"] = choice
    text = st.text_area("Email text (subject and body)", key="text", height=200)
    if st.button("Check email"):
        if not text.strip():
            st.warning("Please paste some text first.")
        else:
            result = clf.classify(text, threshold)
            if result["label"] == "spam":
                st.error(f"Spam (score {result['spam_score']:.2f})")
            else:
                st.success(f"Not spam (score {result['spam_score']:.2f})")
            exp = clf.explain(text)
            st.subheader("Why?")
            if not exp["spam_words"] and not exp["ham_words"]:
                st.info("None of the words in this email are known to the model.")
            else:
                rows = [(w, v) for w, v in exp["spam_words"]] + [(w, v) for w, v in exp["ham_words"]]
                st.bar_chart(pd.DataFrame(rows, columns=["word", "push toward spam"]).set_index("word"))
                st.caption("Positive bars push toward spam, negative bars toward not spam.")

with tab2:
    st.write("Upload a CSV with a `text` column, or `subject` and `body` columns.")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        df = pd.read_csv(up).head(50000)
        if "text" in df.columns:
            texts = df["text"].fillna("").astype(str)
        elif {"subject", "body"} <= set(df.columns):
            texts = df["subject"].fillna("").astype(str) + " " + df["body"].fillna("").astype(str)
        else:
            st.error("Could not find a `text` column or `subject` and `body` columns.")
            st.stop()
        scores = clf.score_many(texts.tolist())
        out = pd.DataFrame({"text": texts.str.slice(0, 120), "spam_score": scores.round(4)})
        out["label"] = ["spam" if s > threshold else "not spam" for s in scores]
        st.write(f"{(out['label'] == 'spam').sum()} of {len(out)} emails marked as spam.")
        st.dataframe(out)
        st.download_button("Download results", out.to_csv(index=False), "spam_results.csv")
