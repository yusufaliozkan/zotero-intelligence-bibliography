"""Build the smart search index: one "meaning fingerprint" (embedding) per item.

Runs in the Update Database v2 workflow after the notebook. It reads all_items.csv
and reuses fingerprints from the previous index for items whose title and abstract
haven't changed, so hourly runs only process new or edited items.

The index is saved as a single .npz file and published (by the workflow) on the
repository's separate `embeddings` branch, which keeps only the latest version so
the main branch's history doesn't grow with every update. The Streamlit app
downloads it from there (see smart_search.py).

Usage:
    python database_update/build_embeddings.py --previous /tmp/previous.npz --out /tmp/embeddings.npz
"""
import argparse
import hashlib
import os
import sys

import numpy as np
import pandas as pd

MODEL_NAME = "BAAI/bge-small-en-v1.5"   # small, free, English; must match smart_search.py
MAX_ABSTRACT_CHARS = 2000                # the model reads ~512 tokens at most
BATCH_SIZE = 64


def item_key(zotero_link: str) -> str:
    return str(zotero_link).rstrip("/").split("/")[-1].strip().upper()


def item_text(row) -> str:
    title = str(row.get("Title") or "").strip()
    abstract = str(row.get("Abstract") or "").strip()
    if abstract.lower() in ("nan", "none"):
        abstract = ""
    abstract = " ".join(abstract.split())[:MAX_ABSTRACT_CHARS]
    return f"{title}. {abstract}".strip() if abstract else title


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def load_previous(path):
    """Return {key: (hash, vector)} from an earlier index, or {} if there isn't a usable one."""
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return {}
    try:
        data = np.load(path, allow_pickle=False)
        if str(data["model"]) != MODEL_NAME:
            print(f"Previous index used {data['model']}; rebuilding everything with {MODEL_NAME}.")
            return {}
        return {k: (h, v) for k, h, v in zip(data["keys"].astype(str), data["hashes"].astype(str), data["vectors"])}
    except Exception as e:
        print(f"Couldn't read the previous index ({e}); rebuilding everything.")
        return {}


def get_embedder():
    from fastembed import TextEmbedding
    model = TextEmbedding(MODEL_NAME)
    return lambda texts: np.array(list(model.passage_embed(texts, batch_size=BATCH_SIZE)), dtype=np.float32)


def build(items: pd.DataFrame, previous: dict, embed):
    items = items.dropna(subset=["Zotero link"]).copy()
    items["key"] = items["Zotero link"].map(item_key)
    items = items.drop_duplicates("key")
    items["text"] = items.apply(item_text, axis=1)
    items = items[items["text"].str.len() > 0]
    items["hash"] = items["text"].map(text_hash)

    todo = [i for i, (k, h) in enumerate(zip(items["key"], items["hash"]))
            if k not in previous or previous[k][0] != h]
    new_vecs = embed(items["text"].iloc[todo].tolist()) if todo else None

    dim = new_vecs.shape[1] if new_vecs is not None else len(next(iter(previous.values()))[1])
    vectors = np.zeros((len(items), dim), dtype=np.float32)
    todo_pos = {i: n for n, i in enumerate(todo)}
    for i, k in enumerate(items["key"]):
        vectors[i] = new_vecs[todo_pos[i]] if i in todo_pos else previous[k][1]

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.where(norms == 0, 1, norms)
    removed = len(set(previous) - set(items["key"]))
    keys = np.array(items["key"].tolist(), dtype=str)      # plain text, so it loads without pickle
    hashes = np.array(items["hash"].tolist(), dtype=str)
    return keys, hashes, vectors.astype(np.float16), len(todo), removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="all_items.csv")
    ap.add_argument("--previous", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    previous = load_previous(args.previous)
    items = pd.read_csv(args.items)
    print(f"{len(items)} items; {len(previous)} fingerprints in the previous index.")

    todo_check = items.dropna(subset=["Zotero link"]).copy()
    todo_check["key"] = todo_check["Zotero link"].map(item_key)
    todo_check["hash"] = todo_check.apply(item_text, axis=1).map(text_hash)
    needed = sum(1 for k, h in zip(todo_check["key"], todo_check["hash"]) if k not in previous or previous[k][0] != h)
    removed = len(set(previous) - set(todo_check["key"]))
    if previous and needed == 0 and removed == 0:
        print("Smart search index is up to date. Nothing to publish.")
        return

    keys, hashes, vectors, n_new, n_removed = build(items, previous, get_embedder() if needed else None)
    np.savez_compressed(args.out, keys=keys, hashes=hashes, vectors=vectors, model=np.array(MODEL_NAME))
    print(f"Index saved: {len(keys)} items ({n_new} new or changed, {n_removed} removed), "
          f"{os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
