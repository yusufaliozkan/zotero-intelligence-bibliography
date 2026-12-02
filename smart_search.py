"""Smart search: find items by meaning rather than exact words (semantic search).

Each item has a "meaning fingerprint" (embedding) built from its title and abstract
by database_update/build_embeddings.py and published on the repo's `embeddings`
branch. A visitor's question is turned into a fingerprint with the same small, free
model, and items are ranked by how close their fingerprints are.

Small meaning models capture the gist of a question well but give little weight to
specific names (places, people, operations). So the ranking also gets a "rare-word
boost": words in the question that appear in very few items (e.g. "Dardanelles",
"Philby", "Mincemeat") lift the items that contain them. Questions without such
words keep the pure meaning-based ranking.

No API key is needed: the model (BAAI/bge-small-en-v1.5, via fastembed) runs inside
the app.
"""
import io
import re
from collections import Counter

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

MODEL_NAME = "BAAI/bge-small-en-v1.5"   # must match database_update/build_embeddings.py
EMBEDDINGS_URL = ("https://raw.githubusercontent.com/yusufaliozkan/"
                  "zotero-intelligence-bibliography/embeddings/embeddings.npz")

RARE_SHARE = 0.005   # a word is "rare" if it appears in fewer than 0.5% of items (~45)
RARE_BOOST = 0.15    # added to an item's score for each rare question word it contains
WORD = re.compile(r"[a-z][a-z0-9\-]+")


@st.cache_resource(show_spinner=False)
def load_model():
    """Load the model once per app process (it's downloaded on first use)."""
    from fastembed import TextEmbedding
    return TextEmbedding(MODEL_NAME)


@st.cache_data(ttl=3600, show_spinner=False)
def load_index():
    """Download the fingerprints at most once an hour, shared by all visitors."""
    r = requests.get(EMBEDDINGS_URL, timeout=60)
    r.raise_for_status()
    data = np.load(io.BytesIO(r.content), allow_pickle=False)
    return data["keys"].astype(str), data["vectors"].astype(np.float32)


@st.cache_resource(ttl=3600, show_spinner=False)
def _item_words(_texts: pd.Series, cache_key) -> tuple:
    """Words in each item, and in how many items each word appears (cached per data version)."""
    words = [set(WORD.findall(t)) for t in _texts]
    counts = Counter(w for ws in words for w in ws)
    return words, dict(counts)


def item_search_texts(items: pd.DataFrame) -> pd.Series:
    return (items["Title"].fillna("").astype(str) + " " + items["Abstract"].fillna("").astype(str)).str.lower()


def rare_question_words(query: str, n_items: int, counts: dict) -> list:
    limit = max(1, int(n_items * RARE_SHARE))
    words = {w for w in WORD.findall(query.lower()) if w not in ENGLISH_STOP_WORDS and len(w) >= 3}
    return sorted(w for w in words if 0 < counts.get(w, 0) <= limit)


def smart_search(query: str, items: pd.DataFrame, top_k: int = 100):
    """Rank items for a plain-language question.

    items needs columns key, Title, Abstract. Returns (results, rare_words), where
    results has columns key, score and mentions (the rare question words each item contains).
    """
    keys, vectors = load_index()
    q = np.asarray(next(iter(load_model().query_embed([query]))), dtype=np.float32)
    q /= np.linalg.norm(q) or 1.0
    ranked = pd.DataFrame({"key": keys, "score": vectors @ q})

    items = items.drop_duplicates("key")
    texts = item_search_texts(items)
    item_words, counts = _item_words(texts, cache_key=(len(items), tuple(items["key"].iloc[[0, -1]])))
    rare = rare_question_words(query, len(items), counts)

    mentions = {}
    if rare:
        for key, ws in zip(items["key"], item_words):
            hit = [w for w in rare if w in ws]
            if hit:
                mentions[key] = hit
        ranked["mentions"] = ranked["key"].map(mentions)
        ranked["score"] += RARE_BOOST * ranked["mentions"].map(lambda m: len(m) if isinstance(m, list) else 0)
    else:
        ranked["mentions"] = None

    return ranked.sort_values("score", ascending=False).head(top_k).reset_index(drop=True), rare
