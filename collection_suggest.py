"""Suggest Zotero collections for a new item, learnt from how the library is already filed.

A small text classifier (scikit-learn) trained on the titles and abstracts in
all_items_duplicated.csv. It runs inside the app: nothing is sent anywhere.
"""
import re

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

LIBRARY = "all_items_duplicated.csv"      # one row per (item, collection)
SURE = 0.3          # suggest every collection scoring at least this
MAYBE = 0.1         # if none does, suggest the best one if it reaches this
MOST = 3


def _text(title, abstract):
    # Podcast descriptions often end with adverts and credits after a dashed line
    abstract = re.split(r"-{5,}", str(abstract or ""))[0]
    abstract = re.sub(r"<[^>]+>|https?://\S+", " ", abstract)
    title = str(title or "")
    return f"{title} {title} {abstract[:3000]}"           # the title counts twice


def train(table):
    """Return (vectoriser, classifier, collection keys) from the library table."""
    table = table.dropna(subset=["Title", "Collection_Key"])
    items = table.groupby("Zotero link").agg(
        title=("Title", "first"), abstract=("Abstract", "first"),
        keys=("Collection_Key", lambda s: sorted(set(s))))
    words = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2,
                            sublinear_tf=True, max_features=60000)
    x = words.fit_transform([_text(t, a) for t, a in zip(items["title"], items["abstract"].fillna(""))])
    labels = MultiLabelBinarizer()
    y = labels.fit_transform(items["keys"])
    model = OneVsRestClassifier(SGDClassifier(loss="log_loss", alpha=1e-5, random_state=0)).fit(x, y)
    return words, model, list(labels.classes_)


@st.cache_resource(ttl=24 * 3600, show_spinner="Learning from your collections…")
def _trained():
    columns = ["Title", "Abstract", "Zotero link", "Collection_Key"]
    return train(pd.read_csv(LIBRARY, usecols=columns))


def pick(model, title, abstract, available) -> list:
    """Keys of the suggested collections, best first. `available`: keys that exist in Zotero."""
    words, classifier, keys = model
    scores = classifier.predict_proba(words.transform([_text(title, abstract)]))[0]
    ranked = sorted(((s, k) for s, k in zip(scores, keys) if k in available), reverse=True)
    chosen = [k for s, k in ranked if s >= SURE][:MOST]
    if not chosen and ranked and ranked[0][0] >= MAYBE:
        chosen = [ranked[0][1]]
    return chosen


def suggest(title, abstract, available) -> list:
    try:
        return pick(_trained(), title, abstract, available)
    except Exception as e:              # suggestions are a help, never a reason to fail
        print(f"Collection suggestions unavailable: {e}")
        return []
