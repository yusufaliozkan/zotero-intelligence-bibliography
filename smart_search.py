"""Smart search: find items by meaning rather than exact words (semantic search).

Each item has a "meaning fingerprint" (embedding) built from its title and abstract
by database_update/build_embeddings.py and published on the repo's `embeddings`
branch. A visitor's question is turned into a fingerprint with the same small, free
model, and items are ranked by how close their fingerprints are.

No API key is needed: the model (BAAI/bge-small-en-v1.5, via fastembed) runs inside
the app.
"""
import io

import numpy as np
import pandas as pd
import requests
import streamlit as st

MODEL_NAME = "BAAI/bge-small-en-v1.5"   # must match database_update/build_embeddings.py
EMBEDDINGS_URL = ("https://raw.githubusercontent.com/yusufaliozkan/"
                  "zotero-intelligence-bibliography/embeddings/embeddings.npz")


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


def smart_search(query: str, top_k: int = 100) -> pd.DataFrame:
    """Return the top_k items closest in meaning to the query: columns key, score (0–1)."""
    keys, vectors = load_index()
    q = np.asarray(next(iter(load_model().query_embed([query]))), dtype=np.float32)
    q /= np.linalg.norm(q) or 1.0
    scores = vectors @ q
    top = np.argsort(-scores)[:top_k]
    return pd.DataFrame({"key": keys[top], "score": scores[top]})


def match_label(score: float) -> str:
    """A rough, human-readable strength for a similarity score."""
    if score >= 0.75:
        return "Strong match"
    if score >= 0.65:
        return "Good match"
    if score >= 0.55:
        return "Related"
    return "Loosely related"
