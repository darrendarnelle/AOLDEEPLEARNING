"""Load data, clean text, and build TF-IDF features."""
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

URL_RE = re.compile(r"https?://\S+|www\.\S+")
NUM_RE = re.compile(r"\d+")
SPACE_RE = re.compile(r"\s+")


def clean_text(text) -> str:
    """Lowercase, replace URLs and numbers with tokens, strip symbols."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = URL_RE.sub(" urltoken ", text)
    text = NUM_RE.sub(" numtoken ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return SPACE_RE.sub(" ", text).strip()


def load_dataset(path: str) -> pd.DataFrame:
    """Return a DataFrame with columns `text` and `label` (1 = spam, 0 = ham).

    Supports the Enron CSV (Subject, Message, Spam/Ham) and any CSV that
    already has `text` and `label` columns.
    """
    df = pd.read_csv(path)
    if {"Subject", "Message", "Spam/Ham"} <= set(df.columns):
        text = df["Subject"].fillna("") + " " + df["Message"].fillna("")
        label = df["Spam/Ham"].str.lower().map({"spam": 1, "ham": 0})
        df = pd.DataFrame({"text": text, "label": label})
    elif not {"text", "label"} <= set(df.columns):
        raise ValueError("CSV needs `text` and `label` columns")
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].map(clean_text)
    return df[df["text"].str.len() > 0].reset_index(drop=True)


def build_vectorizer(max_features: int = 5000) -> TfidfVectorizer:
    return TfidfVectorizer(max_features=max_features, stop_words="english",
                           ngram_range=(1, 2), min_df=2)
